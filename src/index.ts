/**
 * Epicurrents ONNX service — inference with ONNX models in a worker of their own.
 * @package    epicurrents/onnx-service
 * @copyright  2024 Sampsa Lohi
 * @license    Apache-2.0
 */

import GenericOnnxService from './GenericOnnxService'
import OnnxWorker from './workers/OnnxWorker'

export {
    GenericOnnxService,
    OnnxWorker,
}
