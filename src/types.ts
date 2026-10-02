/**
 * ONNX service types.
 * @package    epicurrents/onnx-service
 * @copyright  2024 Sampsa Lohi
 * @license    Apache-2.0
 */

import type {
    AssetService,
    SetupWorkerResponse,
    WorkerResponse,
} from '@epicurrents/core/types'
import type { Tensor } from 'onnxruntime-web'

/**
 * Model loading state.
 */
export type LoadingState = 'error' | 'loaded' | 'loading' | 'not_loaded'
/**
 * Returned value is `true` if loading was successful, `false` otherwise.
 */
export type LoadModelResponse = boolean
/**
 * How a model's input and output tensors are named and shaped.
 *
 * Every field is optional and resolved from the session's own metadata when absent, so a model that
 * declares a fully determined input shape needs none of them. The one thing that cannot be resolved
 * is a symbolic dimension: it is taken as 1, which is right for a batch dimension and wrong for
 * anything else, so a model with a symbolic dimension of its own states its shape here.
 */
export type OnnxModelProperties = {
    /**
     * Shape of the input tensor, as the lengths of its dimensions. The product must equal the length
     * of each prepared sample; a sample of another length is refused rather than reshaped.
     */
    dimensions?: number[]
    /** Name of the input tensor (defaults to the session's first input). */
    input?: string
    /**
     * Name to hold the model under, which a run names to select it (defaults to the model's path).
     *
     * Several models can be loaded at once and all of them stay resident, so the cost of the runtime
     * is paid once however many are in use and switching between them creates no session. Loading
     * over a name that is already held replaces that model and releases the session it replaces.
     */
    name?: string
    /** Name of the output tensor to read the result from (defaults to the session's first output). */
    output?: string
}
/**
 * Progress of a run operation on an array of samples.
 * - `complete`: Number of samples that have been completed.
 * - `success`: An array of one of the following values for each sample:
 *   - true means inference run was successful
 *   - false means there was an error
 *   - null means the sample hasn't been processed yet.
 */
export type OnnxRunProgress = {
    complete: number
    success: (boolean|null)[]
}
export type OnnxRunResponse = WorkerResponse['data'] & {
    /**
     * Inference result for each of the input samples, under the `result` key every commission reply
     * in the family uses, so the generic commission handler resolves the run's promise with it.
     */
    result: OnnxRunResults
}
/**
 * A array of ONNX model inference results for each of the given samples, `null` for a sample whose
 * inference failed.
 */
export type OnnxRunResults = (Tensor.DataType | null)[]
/**
 * Samples to run inference on, and what a model's own preparation step needs to know about them.
 */
export type OnnxRunSamples = {
    /** The samples, each of which becomes one input tensor. */
    samples: Float32Array[]
    /**
     * Name of the model to run, as {@link OnnxModelProperties.name} gave it. Optional while one model
     * is loaded, and required once several are: a run that named none of two would otherwise be
     * answered by whichever was loaded last.
     */
    model?: string
    /**
     * Sampling rate of each sample in Hz, parallel to `samples`. Needed only by a model whose
     * preparation filters or resamples the signal, and refused by such a model when absent.
     */
    samplingRates?: number[]
}
/**
 * Service class for interacting with an ONNX model.
 */
export interface OnnxService extends AssetService {
    /** A promise that resolves after initial setup is done loading (or immediately if no loading is underway). */
    initialSetupPromise: Promise<boolean>
    /** A promise that resolves after the model is done loading (or immediately if no loading is underway). */
    modelLoadedPromise: Promise<boolean>
    /** Names of the models currently loaded, which a run may name to select one. */
    loadedModels: string[]
    /** State of the most recent model load. */
    modelState: LoadingState
    /** Directory the ONNX runtime's files, and any model file, are served from. */
    rootPath: string
    /** Is there a run in progress. */
    isRunInProgress: boolean
    /** Current run progress as a fraction. */
    runProgress: number
    /**
     * Cancel the running model, clearing all progress and results.
     * @returns Promise that resolves with the success of the operation.
     */
    cancelRun (): Promise<boolean>
    /**
     * Load the ONNX model from the given path, keeping any already loaded.
     * @param path - Path to the model file, as the worker can reach it.
     * @param properties - The name to hold the model under and how its tensors are named and shaped (optional; the name defaults to the path and the tensors are resolved from the model's own metadata).
     * @return Promise that fulfills with result of the operation when loading is complete.
     */
    loadModel (path: string, properties?: OnnxModelProperties): Promise<LoadModelResponse>
    /**
     * Release a loaded model, freeing the memory its session holds.
     * @param model - Name of the model, as it was loaded under.
     * @returns Promise that resolves with true if the model was loaded and has been released.
     */
    unloadModel (model: string): Promise<boolean>
    /**
     * Pause the running model. Pause takes effect after the currently active sample has been processed.
     * @param duration - Optional duration of the pause in milliseconds; run is automatically resumed after this time if not zero or empty.
     * @returns Promise that resolves with success of the operation once the run has bene paused.
     */
    pauseRun (duration?: number): Promise<boolean>
    /**
     * Resume the running model.
     * @returns Promise that resolves with the success of the operation.
     */
    resumeRun (): Promise<boolean>
    /**
     * Load ONNX Runtime Web and prepare the web worker for loading a model.
     * @param config - Optional configuration:
     *                 * `rootPath`: URL path to the directory holding ONNX scripts and binaries.
     * @return Promise that fulfills with result of the operation when peparation is complete.
     */
    setupWorker (config?: { rootPath?: string }): Promise<SetupWorkerResponse>
    /**
     * Reset all progress-related parameters, including the target.
     * Any active runs will be stopped.
     */
    resetProgress (): void
    /**
     * Run a loaded model over the given samples.
     * @param samples - Samples to run inference on, as an array or as the samples with the model to run them through and their sampling rates.
     * @returns Final result of the run as an array of individual results for each sample.
     */
    run (samples: Float32Array[] | OnnxRunSamples): Promise<OnnxRunResults>
}
/**
 * Which worker a service drives and under which name.
 */
export type OnnxWorkerSource = {
    /**
     * Construct the worker, called only when the host has registered no override for `overrideKey`.
     *
     * A factory rather than a path, because a worker file is resolved against the module that ships
     * it: a subclass in another package has its worker beside its own build output, not beside this
     * one's.
     */
    createWorker: () => Worker
    /** Name the service registers itself under, which is also the scope its log entries carry. */
    name: string
    /** Key a host registers a worker factory override under, which then takes precedence over `createWorker`. */
    overrideKey: string
}
export type OnnxServiceReject = (reason: string) => void
export type OnnxServiceResolve = (result: unknown) => void
