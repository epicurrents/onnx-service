/**
 * Tests for the worker that drives the inference session.
 *
 * The commissions the worker answers are the whole of its contract, so each case drives it the way
 * the service does — a message in, the replies out — rather than calling its methods.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { WorkerMessage } from '@epicurrents/core/types'
import { FakeSession, ORT, ortModule, resetOrt, sessionsPerPath } from './onnxDouble'

vi.mock('onnxruntime-web', () => ortModule())

const { OnnxWorker } = await import('#workers/OnnxWorker')

/** A worker whose replies are collected instead of posted across a thread boundary. */
class TestWorker extends OnnxWorker {
    replies = [] as WorkerMessage['data'][]
    closed = false
    protected override _postMessage (reply: WorkerMessage['data']) {
        this.replies.push(reply)
    }
    protected override _close () {
        this.closed = true
    }
}

/** Replies to the given action, in the order they were posted. */
const repliesTo = (worker: TestWorker, action: string) => worker.replies.filter(r => r.action === action)

const send = (worker: TestWorker, data: Record<string, unknown>) => {
    return worker.handleMessage({ data } as WorkerMessage)
}

const loadModel = async (worker: TestWorker, props: Record<string, unknown> = {}) => {
    await send(worker, { action: 'load-model', rn: 1, path: '/models/m.onnx', ...props })
}

describe('OnnxWorker', () => {
    let worker: TestWorker
    beforeEach(() => {
        resetOrt()
        worker = new TestWorker()
    })

    describe('load-model', () => {
        it('loads a model from the path alone, and holds it under the path when given no name', async () => {
            await loadModel(worker)
            expect(ORT.created).toEqual(['/models/m.onnx'])
            expect(repliesTo(worker, 'load-model')).toEqual([
                { action: 'load-model', models: ['/models/m.onnx'], result: true, rn: 1, success: true },
            ])
        })

        it('holds the model under the name the commission gives', async () => {
            await loadModel(worker, { name: 'first' })
            expect(repliesTo(worker, 'load-model')[0].models).toEqual(['first'])
        })

        it('takes the input and output names from the session when the commission names none', async () => {
            await loadModel(worker)
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(ORT.session.runs[0].input).toEqual('imageinput')
            expect(repliesTo(worker, 'run')[0].success).toEqual(true)
        })

        it('takes the input shape from the model metadata when the commission gives no dimensions', async () => {
            await loadModel(worker)
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(ORT.session.runs[0].dims).toEqual([1, 1, 4, 1])
        })

        it('prefers the dimensions the commission gives over the model metadata', async () => {
            await loadModel(worker, { dimensions: [2, 2] })
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(ORT.session.runs[0].dims).toEqual([2, 2])
        })

        it('resolves a symbolic dimension to one, which is what a batch dimension means', async () => {
            ORT.session = new FakeSession(
                ['in'], ['out'], [{ isTensor: true, name: 'in', shape: ['batch', 1, 4, 1] }]
            )
            await loadModel(worker)
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(ORT.session.runs[0].dims).toEqual([1, 1, 4, 1])
        })

        it.each([
            [[0, 4]],
            [[-1, 4]],
            [[1, 1.5]],
        ])('refuses the dimensions %j at load rather than once per sample of every run', async (dims) => {
            await loadModel(worker, { dimensions: dims })
            const reply = repliesTo(worker, 'load-model')[0]
            expect(reply.success).toEqual(false)
            expect(reply.error).toContain('not all positive whole numbers')
        })

        it('refuses a model whose shape resolves to nothing rather than guessing one', async () => {
            ORT.session = new FakeSession(['in'], ['out'], [{ isTensor: true, name: 'in', shape: [] }])
            await loadModel(worker)
            const reply = repliesTo(worker, 'load-model')[0]
            expect(reply.success).toEqual(false)
            expect(reply.error).toContain('no shape for input')
        })

        it('reports a model that cannot be loaded as a failure rather than leaving it unanswered', async () => {
            ORT.failCreateWith = 'no such file'
            await loadModel(worker)
            expect(repliesTo(worker, 'load-model')[0].success).toEqual(false)
        })

        it('loads another model while a run is in progress, which is the point of holding several', async () => {
            sessionsPerPath({ '/models/a.onnx': { probabilities: [0.25, 0.75] }, '/models/b.onnx': { probabilities: [0.875, 0.125] } })
            await loadModel(worker, { name: 'a', path: '/models/a.onnx' })
            const running = send(worker, {
                action: 'run', rn: 2, model: 'a',
                samples: [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4])),
            })
            await send(worker, { action: 'load-model', rn: 3, name: 'b', path: '/models/b.onnx' })
            await running
            expect(repliesTo(worker, 'load-model')[1].models).toEqual(['a', 'b'])
            expect(repliesTo(worker, 'run')[0].success).toEqual(true)
        })

        it('refuses to replace the model a run is going through', async () => {
            await loadModel(worker, { name: 'a' })
            const running = send(worker, {
                action: 'run', rn: 2, model: 'a',
                samples: [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4])),
            })
            await send(worker, { action: 'load-model', rn: 3, name: 'a', path: '/models/other.onnx' })
            await running
            expect(ORT.created).toEqual(['/models/m.onnx'])
            expect(repliesTo(worker, 'load-model')[1].error).toContain('while it has a run in progress')
        })

        it('releases the session it replaces when a name is loaded over', async () => {
            const sessions = sessionsPerPath({ '/models/a.onnx': { probabilities: [1, 0] }, '/models/b.onnx': { probabilities: [0, 1] } })
            await loadModel(worker, { name: 'a', path: '/models/a.onnx' })
            await send(worker, { action: 'load-model', rn: 2, name: 'a', path: '/models/b.onnx' })
            // Nothing else holds a reference to the replaced session, so its memory would stay
            // allocated for the life of the worker.
            expect(sessions.get('/models/a.onnx')?.released).toEqual(true)
            expect(repliesTo(worker, 'load-model')[1].models).toEqual(['a'])
        })

        it('releases a session it cannot resolve a shape for rather than keeping it allocated', async () => {
            ORT.session = new FakeSession(['in'], ['out'], [{ isTensor: true, name: 'in', shape: [] }])
            await loadModel(worker)
            expect([repliesTo(worker, 'load-model')[0].success, ORT.session.released]).toEqual([false, true])
        })
    })

    describe('run', () => {
        it('runs inference on every sample and answers with one result each', async () => {
            await loadModel(worker)
            await send(worker, {
                action: 'run',
                rn: 2,
                samples: [new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8])],
            })
            expect(ORT.session.runs.map(r => r.values)).toEqual([[1, 2, 3, 4], [5, 6, 7, 8]])
            const reply = repliesTo(worker, 'run')[0]
            expect(reply.success).toEqual(true)
            expect((reply.result as Float32Array[]).map(r => Array.from(r))).toEqual([
                [0.25, 0.75], [0.25, 0.75],
            ])
        })

        it('keeps each sample its own result rather than one shared by every slot', async () => {
            await loadModel(worker)
            let call = 0
            ORT.session.outputs = { softmax: { data: new Float32Array([0, 1]) } }
            const original = ORT.session.run.bind(ORT.session)
            vi.spyOn(ORT.session, 'run').mockImplementation(async (feeds) => {
                await original(feeds)
                call++
                return { softmax: { data: new Float32Array([call, call*2]) } }
            })
            await send(worker, {
                action: 'run',
                rn: 2,
                samples: [new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8])],
            })
            const results = repliesTo(worker, 'run')[0].result as Float32Array[]
            expect(results.map(r => Array.from(r))).toEqual([[1, 2], [2, 4]])
        })

        it('reports progress after each sample, carrying the run request number', async () => {
            await loadModel(worker)
            await send(worker, {
                action: 'run',
                rn: 7,
                samples: [new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8])],
            })
            expect(repliesTo(worker, 'progress')).toEqual([
                { action: 'progress', complete: 1, rn: 7, success: [true, null] },
                { action: 'progress', complete: 2, rn: 7, success: [true, true] },
            ])
        })

        it('marks only the failing sample unsuccessful and keeps going', async () => {
            await loadModel(worker)
            let call = 0
            vi.spyOn(ORT.session, 'run').mockImplementation(() => {
                call++
                return call === 1
                       ? Promise.reject(new Error('inference failed'))
                       : Promise.resolve({ softmax: { data: new Float32Array([0.125, 0.875]) } })
            })
            await send(worker, {
                action: 'run',
                rn: 2,
                samples: [new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8])],
            })
            const reply = repliesTo(worker, 'run')[0]
            expect(reply.success).toEqual(true)
            const results = reply.result as (Float32Array | null)[]
            expect([results[0], Array.from(results[1] as Float32Array)]).toEqual([null, [0.125, 0.875]])
        })

        it('fails the whole run when a sample does not fit the input shape', async () => {
            await loadModel(worker, { dimensions: [1, 1, 8, 1] })
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            const reply = repliesTo(worker, 'run')[0]
            expect(reply.success).toEqual(false)
            expect(reply.error).toContain('4 values where input')
            expect(ORT.session.runs).toEqual([])
        })

        it('refuses a run before a model has been loaded', async () => {
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(repliesTo(worker, 'run')[0].error).toContain('No model has been loaded')
        })

        it('refuses an empty set of samples', async () => {
            await loadModel(worker)
            await send(worker, { action: 'run', rn: 2, samples: [] })
            expect(repliesTo(worker, 'run')[0].error).toContain('empty set of samples')
        })

        it('refuses a sampling rate list that does not match the samples', async () => {
            await loadModel(worker)
            await send(worker, {
                action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])], samplingRates: [256, 256],
            })
            expect(repliesTo(worker, 'run')[0].error).toContain('2 sampling rates for 1 samples')
        })

        it('refuses a second run while one is in progress', async () => {
            await loadModel(worker)
            const samples = [new Float32Array([1, 2, 3, 4]), new Float32Array([1, 2, 3, 4])]
            const first = send(worker, { action: 'run', rn: 2, samples })
            await send(worker, { action: 'run', rn: 3, samples })
            await first
            const refusal = repliesTo(worker, 'run').find(r => r.rn === 3)
            expect(refusal?.error).toContain('already a run in progress')
        })
    })

    describe('several models at once', () => {
        const twoModels = async () => {
            const sessions = sessionsPerPath({ '/models/a.onnx': { probabilities: [0.25, 0.75] }, '/models/b.onnx': { probabilities: [0.875, 0.125] } })
            await loadModel(worker, { name: 'a', path: '/models/a.onnx' })
            await send(worker, { action: 'load-model', rn: 2, name: 'b', path: '/models/b.onnx' })
            return sessions
        }

        it('runs each model through its own session', async () => {
            const sessions = await twoModels()
            await send(worker, { action: 'run', rn: 3, model: 'a', samples: [new Float32Array([1, 2, 3, 4])] })
            await send(worker, { action: 'run', rn: 4, model: 'b', samples: [new Float32Array([5, 6, 7, 8])] })
            expect([
                sessions.get('/models/a.onnx')?.runs.map(r => r.values),
                sessions.get('/models/b.onnx')?.runs.map(r => r.values),
            ]).toEqual([[[1, 2, 3, 4]], [[5, 6, 7, 8]]])
            const results = repliesTo(worker, 'run').map(r => Array.from((r.result as Float32Array[])[0]))
            expect(results).toEqual([[0.25, 0.75], [0.875, 0.125]])
        })

        it('refuses a run that names no model once several are loaded', async () => {
            await twoModels()
            await send(worker, { action: 'run', rn: 3, samples: [new Float32Array([1, 2, 3, 4])] })
            // Answering with whichever was loaded last would make the result depend on arrival order.
            expect(repliesTo(worker, 'run')[0].error).toContain('named no model')
        })

        it('runs the only loaded model when a run names none', async () => {
            await loadModel(worker, { name: 'only' })
            await send(worker, { action: 'run', rn: 2, samples: [new Float32Array([1, 2, 3, 4])] })
            expect(repliesTo(worker, 'run')[0].success).toEqual(true)
        })

        it('refuses a run naming a model that is not loaded, saying which are', async () => {
            await twoModels()
            await send(worker, { action: 'run', rn: 3, model: 'c', samples: [new Float32Array([1, 2, 3, 4])] })
            expect(repliesTo(worker, 'run')[0].error).toContain(`No model named 'c' is loaded (loaded: a, b)`)
        })

        it('keeps a run on its own model when another is loaded under way', async () => {
            const sessions = sessionsPerPath({ '/models/a.onnx': { probabilities: [0.25, 0.75] }, '/models/b.onnx': { probabilities: [0.875, 0.125] } })
            await loadModel(worker, { name: 'a', path: '/models/a.onnx' })
            const samples = [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4]))
            const running = send(worker, { action: 'run', rn: 2, model: 'a', samples })
            await send(worker, { action: 'load-model', rn: 3, name: 'b', path: '/models/b.onnx' })
            await running
            // Every sample went to the model the run named, none to the one that arrived mid-run.
            expect([
                sessions.get('/models/a.onnx')?.runs.length,
                sessions.get('/models/b.onnx')?.runs.length,
            ]).toEqual([4, 0])
        })

        it('keeps runs serial, refusing a second one even when it names another model', async () => {
            await twoModels()
            const samples = [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4]))
            const first = send(worker, { action: 'run', rn: 3, model: 'a', samples })
            await send(worker, { action: 'run', rn: 4, model: 'b', samples })
            await first
            // One thread, so two runs would interleave without finishing any sooner.
            expect(repliesTo(worker, 'run').find(r => r.rn === 4)?.error).toContain('already a run in progress')
        })

        it('unloads a model, releasing its session and leaving the others', async () => {
            const sessions = await twoModels()
            await send(worker, { action: 'unload-model', rn: 3, model: 'a' })
            expect(repliesTo(worker, 'unload-model')[0].models).toEqual(['b'])
            expect([
                sessions.get('/models/a.onnx')?.released,
                sessions.get('/models/b.onnx')?.released,
            ]).toEqual([true, false])
        })

        it('refuses to unload a model that is not loaded', async () => {
            await loadModel(worker, { name: 'a' })
            await send(worker, { action: 'unload-model', rn: 2, model: 'b' })
            expect(repliesTo(worker, 'unload-model')[0].error).toContain(`No model named 'b' is loaded`)
        })

        it('refuses to unload the model a run is going through', async () => {
            await loadModel(worker, { name: 'a' })
            const running = send(worker, {
                action: 'run', rn: 2, model: 'a',
                samples: [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4])),
            })
            await send(worker, { action: 'unload-model', rn: 3, model: 'a' })
            await running
            expect(repliesTo(worker, 'unload-model')[0].error).toContain('while it has a run in progress')
            expect(repliesTo(worker, 'run')[0].success).toEqual(true)
        })

        it('releases every session on shutdown, not only the one loaded last', async () => {
            const sessions = await twoModels()
            await send(worker, { action: 'shutdown', rn: 3 })
            expect([...sessions.values()].map(s => s.released)).toEqual([true, true])
        })
    })

    describe('pause, resume and cancel', () => {
        const fourSamples = () => [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4]))

        it('leaves the run commission unanswered while paused, and answers it on completion', async () => {
            await loadModel(worker)
            const running = send(worker, { action: 'run', rn: 2, samples: fourSamples() })
            await send(worker, { action: 'pause', rn: 3 })
            await running
            // The pause has taken effect: its own commission is answered and the run's is not.
            expect(repliesTo(worker, 'pause')[0].success).toEqual(true)
            expect(repliesTo(worker, 'run')).toEqual([])
            const processedWhilePaused = ORT.session.runs.length
            await send(worker, { action: 'resume', rn: 4 })
            expect(repliesTo(worker, 'resume')[0].success).toEqual(true)
            expect(repliesTo(worker, 'run')[0].success).toEqual(true)
            expect(ORT.session.runs.length).toEqual(4)
            expect(processedWhilePaused).toBeLessThan(4)
        })

        it('resumes from the sample it stopped at rather than from the start', async () => {
            await loadModel(worker)
            const samples = [1, 2, 3, 4].map(v => new Float32Array([v, v, v, v]))
            const running = send(worker, { action: 'run', rn: 2, samples })
            await send(worker, { action: 'pause', rn: 3 })
            await running
            await send(worker, { action: 'resume', rn: 4 })
            // Every sample exactly once, in order, across the pause.
            expect(ORT.session.runs.map(r => r.values[0])).toEqual([1, 2, 3, 4])
        })

        it('answers the cancelled run as a failure, so nothing waits for a run that will not finish', async () => {
            await loadModel(worker)
            const running = send(worker, { action: 'run', rn: 2, samples: fourSamples() })
            await send(worker, { action: 'cancel', rn: 3 })
            await running
            expect(repliesTo(worker, 'cancel')[0].success).toEqual(true)
            const runReply = repliesTo(worker, 'run')[0]
            expect(runReply.success).toEqual(false)
            expect(runReply.error).toContain('cancelled')
        })

        it('does not answer a run a cancel already answered, even on its last sample', async () => {
            await loadModel(worker)
            const samples = fourSamples()
            // The cancel lands while the final inference is in flight, which is the gap the loop
            // yields in: a loop that asked only how many samples were left would carry on from here
            // to its completion reply and answer the cancelled run a second time, as a success.
            let inferences = 0
            vi.spyOn(ORT.session, 'run').mockImplementation(async () => {
                inferences++
                if (inferences === samples.length) {
                    await send(worker, { action: 'cancel', rn: 9 })
                }
                return { softmax: { data: new Float32Array([0.25, 0.75]) } }
            })
            await send(worker, { action: 'run', rn: 2, samples })
            const runReplies = repliesTo(worker, 'run')
            expect(runReplies.length).toEqual(1)
            expect([runReplies[0].success, repliesTo(worker, 'cancel')[0].success]).toEqual([false, true])
        })

        it('refuses a pause with no run, a resume with no pause and a cancel with no run', async () => {
            await loadModel(worker)
            await send(worker, { action: 'pause', rn: 2 })
            await send(worker, { action: 'resume', rn: 3 })
            await send(worker, { action: 'cancel', rn: 4 })
            expect([
                repliesTo(worker, 'pause')[0].success,
                repliesTo(worker, 'resume')[0].success,
                repliesTo(worker, 'cancel')[0].success,
            ]).toEqual([false, false, false])
        })

        it('refuses a second resume while the run it resumed is still going', async () => {
            await loadModel(worker)
            const running = send(worker, { action: 'run', rn: 2, samples: fourSamples() })
            await send(worker, { action: 'pause', rn: 3 })
            await running
            const resumed = send(worker, { action: 'resume', rn: 4 })
            await send(worker, { action: 'resume', rn: 5 })
            await resumed
            expect(repliesTo(worker, 'resume').find(r => r.rn === 5)?.success).toEqual(false)
            // One pass over each sample, not two.
            expect(ORT.session.runs.length).toEqual(4)
        })
    })

    describe('setup-worker, shutdown and settings', () => {
        it.each([
            ['/app/onnx', '/app/onnx/'],
            ['/app/onnx/', '/app/onnx/'],
            ['/app/onnx///', '/app/onnx/'],
        ])('points the runtime at %s as the directory %s', async (given, expected) => {
            await send(worker, { action: 'setup-worker', rn: 1, path: given })
            // The runtime concatenates this onto the WebAssembly file's name and resolves the glue
            // module against it as a URL, so without the trailing slash it asks for a file that does
            // not exist, in a directory above the one it was given.
            expect(ORT.env.wasm.wasmPaths).toEqual(expected)
            expect(repliesTo(worker, 'setup-worker')[0].success).toEqual(true)
        })

        it('answers shutdown, releases the session it holds and closes', async () => {
            await loadModel(worker)
            await send(worker, { action: 'shutdown', rn: 2 })
            expect([
                repliesTo(worker, 'shutdown')[0].success,
                ORT.session.released,
                worker.closed,
            ]).toEqual([true, true, true])
        })

        it('answers shutdown even when releasing the session fails', async () => {
            await loadModel(worker)
            vi.spyOn(ORT.session, 'release').mockRejectedValue(new Error('cannot release'))
            await send(worker, { action: 'shutdown', rn: 2 })
            expect(repliesTo(worker, 'shutdown')[0].success).toEqual(true)
        })

        it('fails a run still in progress when shutting down', async () => {
            await loadModel(worker)
            const running = send(worker, {
                action: 'run', rn: 2, samples: [0, 1, 2, 3].map(() => new Float32Array([1, 2, 3, 4])),
            })
            await send(worker, { action: 'shutdown', rn: 3 })
            await running
            expect(repliesTo(worker, 'run')[0].success).toEqual(false)
        })

        it('answers an action it does not support rather than leaving its commission open', async () => {
            await send(worker, { action: 'make-coffee', rn: 1 })
            expect(repliesTo(worker, 'make-coffee')[0]).toEqual({
                action: 'make-coffee',
                error: `Action 'make-coffee' is not supported by this worker.`,
                rn: 1,
                success: false,
            })
        })
    })
})
