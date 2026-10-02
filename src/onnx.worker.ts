/**
 * Epicurrents generic ONNX worker. The commissions are answered by {@link OnnxWorker}; this module
 * is the worker entry that gives it a thread to run on.
 * @package    epicurrents/onnx-service
 * @copyright  2024 Sampsa Lohi
 * @license    Apache-2.0
 */

import type { WorkerMessage } from '@epicurrents/core/types'
import { Log } from 'scoped-event-log'
import OnnxWorker from '#workers/OnnxWorker'

const SCOPE = 'onnx.worker'

const WORKER = new OnnxWorker()

onmessage = async (message: WorkerMessage) => {
    if (!message?.data?.action) {
        return
    }
    Log.debug(`Received message with action ${message.data.action}.`, SCOPE)
    await WORKER.handleMessage(message)
}
