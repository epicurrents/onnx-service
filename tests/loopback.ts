/**
 * A worker stand-in that runs the real worker on this thread.
 *
 * The defect this is built to catch is a disagreement between the two halves: the service sending a
 * commission the worker will not accept, or the worker replying under a key the service does not
 * read. Neither half can see that on its own, and a scripted double of either hides it by
 * construction — it answers what the test author believed the other half wanted. So the service is
 * driven against the actual worker class, with the thread boundary replaced by an event dispatch.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

import type { WorkerMessage } from '@epicurrents/core/types'
import { OnnxWorker } from '#workers/OnnxWorker'

/**
 * Give the worker the loopback's transport: replies are dispatched back as messages rather than
 * posted across a thread boundary, and closing is recorded instead of ending the thread.
 */
const asLoopback = (channel: EventTarget) => {
    return new (class extends OnnxWorker {
        closed = false
        protected override _postMessage (reply: WorkerMessage['data']) {
            queueMicrotask(() => {
                channel.dispatchEvent(new MessageEvent('message', { data: reply }))
            })
        }
        protected override _close () {
            this.closed = true
        }
    })()
}

/**
 * A `Worker` as far as `GenericService` is concerned, delivering each commission to a real
 * {@link OnnxWorker} and each reply back as a `message` event.
 */
export class LoopbackWorker extends EventTarget {
    /** Commissions posted to the worker, in order. */
    posted = [] as WorkerMessage['data'][]
    /**
     * Actions answered with a failure instead of being delivered to the worker.
     *
     * The worker refuses a commission whose precondition has lapsed — a pause for a run that has just
     * finished, a cancel for one already cancelled — and the service can commission either before it
     * has processed the reply that would have told it so. Naming the action here reproduces that
     * without having to win a race.
     */
    refusing = new Set<string>()
    terminated = false
    onerror: ((event: unknown) => void) | null = null
    onmessageerror: ((event: unknown) => void) | null = null
    readonly worker: OnnxWorker

    constructor () {
        super()
        this.worker = asLoopback(this)
    }

    postMessage (data: WorkerMessage['data']) {
        this.posted.push(data)
        queueMicrotask(() => {
            if (this.refusing.has(data.action)) {
                this.dispatchEvent(new MessageEvent('message', {
                    data: {
                        action: data.action,
                        error: `The worker refused action '${data.action}'.`,
                        rn: data.rn,
                        success: false,
                    },
                }))
                return
            }
            void this.worker.handleMessage({ data } as WorkerMessage)
        })
    }

    terminate () {
        this.terminated = true
    }

    /** Commissions posted for the given action, in order. */
    postedFor (action: string) {
        return this.posted.filter(message => message.action === action)
    }
}

/**
 * Let every queued microtask and timer callback run, so a commission that crosses the loopback
 * several times has settled before the assertions.
 */
export const settle = async (turns = 6) => {
    for (let turn = 0; turn < turns; turn++) {
        await new Promise(resolve => setTimeout(resolve, 0))
    }
}

/**
 * Wait until `condition` holds, or fail the test by timing out.
 *
 * For work that was started rather than awaited — an analysis a cache update continues on its own.
 * A fixed number of turns cannot be used for it: the worker yields a macrotask per sample, so the
 * number needed is the number of samples the work turns out to involve, and a count that is enough
 * today becomes a test that passes for the wrong reason the moment a pass covers more epochs.
 * @param condition - What is being waited for.
 * @param turns - Most turns to wait (default 500, which is a fraction of a second of real time).
 */
export const waitFor = async (condition: () => boolean, turns = 500) => {
    for (let turn = 0; turn < turns && !condition(); turn++) {
        await new Promise(resolve => setTimeout(resolve, 0))
    }
    if (!condition()) {
        throw new Error(`The condition did not hold within ${turns} turns.`)
    }
}
