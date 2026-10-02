// @vitest-environment jsdom
/**
 * Tests for the points a model package extends this one through.
 *
 * Nothing in this package overrides them, so without these cases they would be exercised only by a
 * package downstream — which is the same as untested, as far as this one can tell. What is pinned is
 * the contract each seam offers: what a preparation is handed, what happens to a run when it refuses
 * or throws, and which worker a service ends up driving.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { WorkerMessage } from '@epicurrents/core/types'
import type { OnnxWorkerSource } from '#types'
import { ORT, ortModule, resetOrt } from './onnxDouble'
import { LoopbackWorker, settle } from './loopback'

vi.mock('onnxruntime-web', () => ortModule())

const { EventBus } = await import('@epicurrents/core')
const { OnnxWorker } = await import('#workers/OnnxWorker')
const GenericOnnxService = (await import('#root/src/GenericOnnxService')).default

/** What a preparation was handed, in the order the samples were given. */
type PreparationCall = {
    index: number
    length: number
    model: string
    samplingRate: number | undefined
}

/** A worker whose preparation records its arguments and can be told to refuse or throw. */
class PreparingWorker extends OnnxWorker {
    static calls = [] as PreparationCall[]
    static refuseWith: string | null = null
    static throwWith: string | null = null
    /** Length of the prepared sample, for the case where a preparation returns the wrong one. */
    static preparedLength: number | null = null
    replies = [] as WorkerMessage['data'][]

    protected override _postMessage (reply: WorkerMessage['data']) {
        this.replies.push(reply)
    }
    protected override _close () {}

    protected override _prepareSample (
        sample: Float32Array,
        samplingRate: number | undefined,
        index: number,
        model: string
    ) {
        PreparingWorker.calls.push({ index, length: sample.length, model, samplingRate })
        if (PreparingWorker.throwWith) {
            throw new Error(PreparingWorker.throwWith)
        }
        if (PreparingWorker.refuseWith) {
            return PreparingWorker.refuseWith
        }
        if (PreparingWorker.preparedLength !== null) {
            return new Float32Array(PreparingWorker.preparedLength)
        }
        // Doubled, so a sample that reached the session unprepared is visible in what it was run with.
        return sample.map(value => value*2)
    }
}

/**
 * A worker as these cases drive it. Structural rather than the class, because the class arrives
 * through a dynamic import — a value binding, which cannot also be named as a type.
 */
type CollectingWorker = {
    handleMessage: (message: WorkerMessage) => Promise<boolean>
    replies: WorkerMessage['data'][]
}

const send = (worker: CollectingWorker, data: Record<string, unknown>) => {
    return worker.handleMessage({ data } as WorkerMessage)
}

describe('the extension points a model package uses', () => {
    beforeEach(() => {
        resetOrt()
        PreparingWorker.calls = []
        PreparingWorker.refuseWith = null
        PreparingWorker.throwWith = null
        PreparingWorker.preparedLength = null
    })

    describe('the sample preparation', () => {
        const loadAndRun = async (worker: PreparingWorker, run: Record<string, unknown> = {}) => {
            await send(worker, { action: 'load-model', rn: 1, name: 'm', path: '/m.onnx' })
            await send(worker, {
                action: 'run',
                rn: 2,
                model: 'm',
                samples: [new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8])],
                ...run,
            })
            return worker.replies.filter(r => r.action === 'run')[0]
        }

        it('passes the samples through unchanged by default', async () => {
            const plain = new (class extends OnnxWorker {
                replies = [] as WorkerMessage['data'][]
                protected override _postMessage (reply: WorkerMessage['data']) { this.replies.push(reply) }
                protected override _close () {}
            })()
            await send(plain, { action: 'load-model', rn: 1, name: 'm', path: '/m.onnx' })
            await send(plain, { action: 'run', rn: 2, model: 'm', samples: [new Float32Array([1, 2, 3, 4])] })
            expect(ORT.session.runs[0].values).toEqual([1, 2, 3, 4])
        })

        it('hands every sample to the preparation and runs what it returns', async () => {
            const worker = new PreparingWorker()
            await loadAndRun(worker)
            expect(ORT.session.runs.map(r => r.values)).toEqual([[2, 4, 6, 8], [10, 12, 14, 16]])
        })

        it('tells the preparation the index, the sampling rate and which model is being run', async () => {
            const worker = new PreparingWorker()
            await loadAndRun(worker, { samplingRates: [256, 512] })
            expect(PreparingWorker.calls).toEqual([
                { index: 0, length: 4, model: 'm', samplingRate: 256 },
                { index: 1, length: 4, model: 'm', samplingRate: 512 },
            ])
        })

        it('leaves the sampling rate undefined when the run carried none', async () => {
            const worker = new PreparingWorker()
            await loadAndRun(worker)
            expect(PreparingWorker.calls.map(call => call.samplingRate)).toEqual([undefined, undefined])
        })

        it('fails the run on the first sample a preparation refuses, naming its reason', async () => {
            const worker = new PreparingWorker()
            PreparingWorker.refuseWith = 'this epoch is unusable'
            const reply = await loadAndRun(worker)
            expect(reply.success).toEqual(false)
            expect(reply.error).toContain('this epoch is unusable')
            // Refused before any inference, and not repeated for the samples after it.
            expect([ORT.session.runs.length, PreparingWorker.calls.length]).toEqual([0, 1])
        })

        it('fails the run rather than propagating when a preparation throws', async () => {
            const worker = new PreparingWorker()
            PreparingWorker.throwWith = 'the filter blew up'
            const reply = await loadAndRun(worker)
            // A throw reaching the message dispatcher would answer the commission a second time.
            expect(worker.replies.filter(r => r.action === 'run').length).toEqual(1)
            expect(reply.error).toContain('the filter blew up')
        })

        it('fails the run when a preparation returns a sample of the wrong length', async () => {
            const worker = new PreparingWorker()
            PreparingWorker.preparedLength = 7
            const reply = await loadAndRun(worker)
            expect(reply.error).toContain('7 values where input')
        })
    })

    describe('the worker a service drives', () => {
        let loopback: LoopbackWorker
        let override: (() => Worker) | null

        /** A service that drives whichever worker the source it is constructed with supplies. */
        class SourcedService extends GenericOnnxService {
            constructor (source: OnnxWorkerSource) {
                super(undefined, source)
            }
        }

        beforeEach(() => {
            loopback = new LoopbackWorker()
            override = null
            ;(window as unknown as { __EPICURRENTS__: unknown }).__EPICURRENTS__ = {
                APP: {},
                EVENT_BUS: new EventBus(),
                RUNTIME: {
                    SETTINGS: {
                        app: {},
                        modules: {},
                        _CLONABLE: { app: {}, modules: {} },
                        removeAllPropertyUpdateHandlersFor: () => undefined,
                    },
                    getWorkerOverride: (key: string) => (key === 'extending' && override ? override() : null),
                },
            }
        })

        it('constructs the worker its source supplies when the host registered no override', async () => {
            const createWorker = vi.fn(() => loopback as unknown as Worker)
            const service = new SourcedService({ createWorker, name: 'Extending', overrideKey: 'extending' })
            await settle()
            // The factory is the extending package's own, so its worker file is resolved against the
            // module that ships it rather than against this package's build output.
            expect(createWorker).toHaveBeenCalledTimes(1)
            await expect(service.initialSetupPromise).resolves.toEqual(true)
        })

        it('prefers a host override registered under the source its key names', async () => {
            const createWorker = vi.fn(() => loopback as unknown as Worker)
            const registered = new LoopbackWorker()
            override = () => registered as unknown as Worker
            const service = new SourcedService({ createWorker, name: 'Extending', overrideKey: 'extending' })
            await settle()
            expect(createWorker).not.toHaveBeenCalled()
            expect(registered.postedFor('setup-worker').length).toEqual(1)
            await expect(service.initialSetupPromise).resolves.toEqual(true)
        })

        it('registers itself under the name its source gives', async () => {
            const service = new SourcedService({
                createWorker: () => loopback as unknown as Worker,
                name: 'Extending',
                overrideKey: 'extending',
            })
            await settle()
            expect(service.name).toEqual('Extending')
        })
    })
})
