// @vitest-environment jsdom
/**
 * Tests for the main-thread half of the service, driven against the real worker.
 *
 * The cases are about the service's side of the commission contract: what it sends, what it does
 * with what comes back, and what it answers when a commission is refused. The worker is the real one
 * (see loopback.ts), so a commission the worker would not accept fails here rather than passing
 * against a double built to accept it.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FakeSession, ORT, ortModule, resetOrt, sessionsPerPath } from './onnxDouble'
import { LoopbackWorker, settle } from './loopback'

vi.mock('onnxruntime-web', () => ortModule())

const { EventBus } = await import('@epicurrents/core')
const GenericOnnxService = (await import('#root/src/GenericOnnxService')).default

/** The service is abstract only so that a package extends it; nothing is left unimplemented. */
class TestOnnxService extends GenericOnnxService {}

let loopback: LoopbackWorker

const sample = () => new Float32Array([1, 2, 3, 4])

const makeService = async () => {
    const service = new TestOnnxService()
    await settle()
    return service
}

const loadedService = async (path = '/models/m.onnx', properties?: { dimensions?: number[] }) => {
    const service = await makeService()
    const loaded = await service.loadModel(path, properties)
    return { loaded, service }
}

describe('GenericOnnxService', () => {
    beforeEach(() => {
        resetOrt()
        loopback = new LoopbackWorker()
        ;(window as unknown as { __EPICURRENTS__: unknown }).__EPICURRENTS__ = {
            // `APP` and `EVENT_BUS` are what every asset's constructor looks for, and the service is
            // an asset; without them it falls back to a bus of its own and logs the absence.
            APP: {},
            EVENT_BUS: new EventBus(),
            RUNTIME: {
                SETTINGS: {
                    app: {},
                    modules: {},
                    _CLONABLE: { app: {}, modules: {} },
                    removeAllPropertyUpdateHandlersFor: () => undefined,
                },
                getWorkerOverride: () => loopback as unknown as Worker,
            },
        }
    })
    afterEach(() => {
        vi.restoreAllMocks()
    })

    describe('setup', () => {
        it('points the worker at an onnx directory beside the document by default', async () => {
            await makeService()
            expect(loopback.postedFor('setup-worker')[0].path).toEqual('/onnx')
            expect(ORT.env.wasm.wasmPaths).toEqual('/onnx/')
        })

        it.each(['/assets/ort', '/assets/ort/'])('passes the configured root path %s through', async (given) => {
            const service = new TestOnnxService({ rootPath: given })
            await settle()
            await service.initialSetupPromise
            expect(ORT.env.wasm.wasmPaths).toEqual('/assets/ort/')
            // A caller joining a file name to the root gets one separator, whichever form it gave.
            expect(service.rootPath).toEqual('/assets/ort')
        })

        it('resolves the initial setup promise once the worker has answered', async () => {
            const service = await makeService()
            await expect(service.initialSetupPromise).resolves.toEqual(true)
        })
    })

    describe('loadModel', () => {
        it('loads a model and reports it loaded', async () => {
            const { loaded, service } = await loadedService()
            expect([loaded, service.modelState]).toEqual([true, 'loaded'])
            expect(ORT.created).toEqual(['/models/m.onnx'])
        })

        it('sends the path and nothing else when the caller states no model properties', async () => {
            await loadedService()
            expect(loopback.postedFor('load-model')[0]).toEqual({
                action: 'load-model',
                path: '/models/m.onnx',
                rn: expect.any(Number) as number,
            })
        })

        it('sends the model properties the caller states', async () => {
            const service = await makeService()
            await service.loadModel('/m.onnx', { dimensions: [1, 1, 4, 1], input: 'in', output: 'out' })
            const commission = loopback.postedFor('load-model')[0]
            expect({
                dimensions: commission.dimensions,
                input: commission.input,
                output: commission.output,
            }).toEqual({ dimensions: [1, 1, 4, 1], input: 'in', output: 'out' })
        })

        it('reports a refused load as a failure rather than throwing', async () => {
            ORT.failCreateWith = 'no such model'
            const { loaded, service } = await loadedService()
            expect([loaded, service.modelState]).toEqual([false, 'error'])
        })

        it('reports the models it holds, as the worker reported them', async () => {
            const { service } = await loadedService()
            expect(service.loadedModels).toEqual(['/models/m.onnx'])
        })

        it('holds several models at once, so the runtime is instantiated once for all of them', async () => {
            sessionsPerPath({ '/a.onnx': { probabilities: [0.25, 0.75] }, '/b.onnx': { probabilities: [0.875, 0.125] } })
            const service = await makeService()
            await service.loadModel('/a.onnx', { name: 'a' })
            await service.loadModel('/b.onnx', { name: 'b' })
            expect(service.loadedModels).toEqual(['a', 'b'])
            // One worker, so one runtime, however many models it holds.
            expect(loopback.postedFor('setup-worker').length).toEqual(1)
        })

        it('loads a second model while the first is running, without disturbing the run', async () => {
            const sessions = sessionsPerPath({
                '/a.onnx': { probabilities: [0.25, 0.75] },
                '/b.onnx': { probabilities: [0.875, 0.125] },
            })
            const service = await makeService()
            await service.loadModel('/a.onnx', { name: 'a' })
            const running = service.run({ model: 'a', samples: [sample(), sample(), sample(), sample()] })
            expect(await service.loadModel('/b.onnx', { name: 'b' })).toEqual(true)
            expect((await running).length).toEqual(4)
            expect([service.loadedModels, sessions.get('/b.onnx')?.runs.length]).toEqual([['a', 'b'], 0])
        })

        it('runs the model a caller names, and refuses one that is not loaded', async () => {
            const sessions = sessionsPerPath({ '/a.onnx': { probabilities: [0.25, 0.75] }, '/b.onnx': { probabilities: [0.875, 0.125] } })
            const service = await makeService()
            await service.loadModel('/a.onnx', { name: 'a' })
            await service.loadModel('/b.onnx', { name: 'b' })
            const fromB = await service.run({ model: 'b', samples: [sample()] })
            expect(Array.from(fromB[0] as Float32Array)).toEqual([0.875, 0.125])
            expect(sessions.get('/a.onnx')?.runs).toEqual([])
            expect(await service.run({ model: 'c', samples: [sample()] })).toEqual([])
            // Refused before a commission was posted, so the worker was never asked.
            expect(loopback.postedFor('run').length).toEqual(1)
        })

        it('keeps a loaded model runnable after a later load fails', async () => {
            const { service } = await loadedService()
            ORT.failCreateWith = 'no such model file'
            expect(await service.loadModel('/broken.onnx', { name: 'broken' })).toEqual(false)
            // `modelState` describes the failed attempt; what matters for a run is what is loaded.
            expect([service.modelState, service.loadedModels]).toEqual(['error', ['/models/m.onnx']])
            expect((await service.run([sample()])).length).toEqual(1)
        })

        it('unloads a model and stops reporting it', async () => {
            const sessions = sessionsPerPath({ '/a.onnx': { probabilities: [0.25, 0.75] }, '/b.onnx': { probabilities: [0.875, 0.125] } })
            const service = await makeService()
            await service.loadModel('/a.onnx', { name: 'a' })
            await service.loadModel('/b.onnx', { name: 'b' })
            expect(await service.unloadModel('a')).toEqual(true)
            expect(service.loadedModels).toEqual(['b'])
            expect(sessions.get('/a.onnx')?.released).toEqual(true)
        })

        it('reports an unload the worker refuses rather than rejecting', async () => {
            const { service } = await loadedService()
            await expect(service.unloadModel('absent')).resolves.toEqual(false)
            expect(service.loadedModels).toEqual(['/models/m.onnx'])
        })
    })

    describe('run', () => {
        it('resolves with one result per sample', async () => {
            const { service } = await loadedService()
            const results = await service.run([sample(), sample()])
            expect(results.map(r => Array.from(r as Float32Array))).toEqual([[0.25, 0.75], [0.25, 0.75]])
        })

        it('accepts the samples with their sampling rates and passes the rates on', async () => {
            const { service } = await loadedService()
            await service.run({ samples: [sample(), sample()], samplingRates: [256, 512] })
            expect(loopback.postedFor('run')[0].samplingRates).toEqual([256, 512])
        })

        it('refuses to run before a model has loaded', async () => {
            const service = await makeService()
            expect(await service.run([sample()])).toEqual([])
            expect(loopback.postedFor('run')).toEqual([])
        })

        it('names the model in the commission when the caller named one', async () => {
            const { service } = await loadedService()
            await service.run({ model: '/models/m.onnx', samples: [sample()] })
            expect(loopback.postedFor('run')[0].model).toEqual('/models/m.onnx')
        })

        it('waits for a load in progress rather than refusing the run', async () => {
            const service = await makeService()
            const loading = service.loadModel('/m.onnx')
            const results = await service.run([sample()])
            await loading
            expect(results.length).toEqual(1)
        })

        it('refuses an empty set of samples', async () => {
            const { service } = await loadedService()
            expect(await service.run([])).toEqual([])
        })

        it('refuses a second run while one is in progress', async () => {
            const { service } = await loadedService()
            const first = service.run([sample(), sample(), sample(), sample()])
            const second = await service.run([sample()])
            await first
            expect(second).toEqual([])
        })

        it('reports a run the worker fails as no results rather than throwing', async () => {
            const { service } = await loadedService('/m.onnx', { dimensions: [1, 1, 8, 1] })
            await expect(service.run([sample()])).resolves.toEqual([])
        })

        it('marks the run finished once it resolves', async () => {
            const { service } = await loadedService()
            const running = service.run([sample(), sample()])
            expect(service.isRunInProgress).toEqual(true)
            await running
            expect(service.isRunInProgress).toEqual(false)
        })
    })

    describe('progress', () => {
        it('advances runProgress as the worker reports samples complete', async () => {
            const { service } = await loadedService()
            const seen = [] as number[]
            service.onPropertyChange('runProgress', () => seen.push(service.runProgress), 'test')
            await service.run([sample(), sample(), sample(), sample()])
            expect(seen).toEqual([0, 0.25, 0.5, 0.75, 1])
        })

        it('relays progress to watchers of the run action', async () => {
            const { service } = await loadedService()
            const seen = [] as number[]
            service.addActionWatcher('run', update => seen.push(update.complete as number), 'test')
            await service.run([sample(), sample()])
            expect(seen).toEqual([0, 1, 2])
        })

        it('discards progress belonging to a run that is no longer the active one', async () => {
            const { service } = await loadedService()
            await service.run([sample(), sample()])
            expect(service.runProgress).toEqual(1)
            // A late report from the finished run, as a cancelled run's last message would arrive.
            loopback.dispatchEvent(new MessageEvent('message', {
                data: { action: 'progress', complete: 99, rn: loopback.postedFor('run')[0].rn },
            }))
            await settle(1)
            expect(service.runProgress).toEqual(1)
        })

        it('resets progress to zero on request', async () => {
            const { service } = await loadedService()
            await service.run([sample(), sample()])
            service.resetProgress()
            expect(service.runProgress).toEqual(0)
        })
    })

    describe('pause, resume and cancel', () => {
        const fourSamples = () => [0, 1, 2, 3].map(sample)

        it('pauses a run, leaving it unresolved, and resolves it after a resume', async () => {
            const { service } = await loadedService()
            let resolved = false
            const running = service.run(fourSamples()).then(results => {
                resolved = true
                return results
            })
            expect(await service.pauseRun()).toEqual(true)
            await settle()
            expect([resolved, service.isRunInProgress]).toEqual([false, false])
            expect(await service.resumeRun()).toEqual(true)
            const results = await running
            expect([resolved, results.length]).toEqual([true, 4])
        })

        it('resumes a paused run automatically after the duration given', async () => {
            vi.useFakeTimers({ shouldAdvanceTime: true })
            try {
                const { service } = await loadedService()
                const running = service.run(fourSamples())
                await service.pauseRun(5)
                await vi.advanceTimersByTimeAsync(10)
                expect((await running).length).toEqual(4)
            } finally {
                vi.useRealTimers()
            }
        })

        it('cancels a run, resolving it with no results and clearing progress', async () => {
            const { service } = await loadedService()
            const running = service.run(fourSamples())
            expect(await service.cancelRun()).toEqual(true)
            expect(await running).toEqual([])
            expect([service.isRunInProgress, service.runProgress]).toEqual([false, 0])
        })

        it('reports a pause the worker refuses rather than rejecting out of pauseRun', async () => {
            const { service } = await loadedService()
            const running = service.run(fourSamples())
            loopback.refusing.add('pause')
            await expect(service.pauseRun()).resolves.toEqual(false)
            loopback.refusing.delete('pause')
            await service.resumeRun()
            await running
        })

        it('reports a cancel the worker refuses rather than rejecting out of cancelRun', async () => {
            const { service } = await loadedService()
            const running = service.run(fourSamples())
            loopback.refusing.add('cancel')
            await expect(service.cancelRun()).resolves.toEqual(false)
            // The progress is cleared either way: a caller asking for a cancel is told it failed, and
            // is not left reading a progress fraction for a run nobody is driving.
            expect(service.runProgress).toEqual(0)
            loopback.refusing.delete('cancel')
            await service.cancelRun().catch(() => undefined)
            await running
        })

        it('answers a pause, a resume and a cancel with no run in progress rather than throwing', async () => {
            const { service } = await loadedService()
            await expect(service.pauseRun()).resolves.toEqual(false)
            await expect(service.cancelRun()).resolves.toEqual(false)
            await expect(service.resumeRun()).resolves.toEqual(false)
            // A resume the worker refused must not leave the service claiming a run.
            expect(service.isRunInProgress).toEqual(false)
        })
    })

    describe('shutdown', () => {
        it('shuts the service down, which needs every commission it awaits to be answered', async () => {
            const { service } = await loadedService()
            await service.shutdown()
            expect([loopback.terminated, ORT.session.released]).toEqual([true, true])
            expect(service.loadedModels).toEqual([])
        })

        it('releases a run still in progress so nothing awaits it past the shutdown', async () => {
            const { service } = await loadedService()
            const running = service.run([0, 1, 2, 3].map(sample))
            await service.shutdown()
            await expect(running).resolves.toEqual([])
        })
    })

    describe('the model the session reports', () => {
        it('reads the output the model names rather than one of its own', async () => {
            ORT.session = new FakeSession(
                ['Input'],
                ['SM1'],
                [{ isTensor: true, name: 'Input', shape: [1, 1, 4, 1] }],
                { SM1: { data: new Float32Array([0.5, 0.5]) } },
            )
            const { service } = await loadedService()
            const results = await service.run([sample()])
            expect(Array.from(results[0] as Float32Array)).toEqual([0.5, 0.5])
            expect(ORT.session.runs[0].input).toEqual('Input')
        })
    })
})
