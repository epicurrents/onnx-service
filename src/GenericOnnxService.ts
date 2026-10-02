/**
 * ONNX service. This class communicates with a worker running a ONNX model.
 * @package    epicurrents/onnx-service
 * @copyright  2024 Sampsa Lohi
 * @license    Apache-2.0
 */

import { GenericService } from '@epicurrents/core'
import { type SetupWorkerResponse, type WorkerResponse } from '@epicurrents/core/types'
import { Log } from 'scoped-event-log'
import {
    type LoadingState,
    type LoadModelResponse,
    type OnnxModelProperties,
    type OnnxRunResults,
    type OnnxRunSamples,
    type OnnxService,
    type OnnxWorkerSource,
} from '#types'

/**
 * Path of this package's own worker, beside this module in the build output.
 *
 * Held in a constant so the bundler does not read it: the ONNX runtime loads its WebAssembly at run
 * time from a path the host supplies, so a worker must stay a file of its own rather than being
 * inlined into this module, as every other package in the family does with its worker.
 */
const WORKER_PATH = './onnx.worker.js'

/** Where a service finds the worker it drives, when the host has registered no override for it. */
const DEFAULT_WORKER: OnnxWorkerSource = {
    createWorker: () => new Worker(new URL(WORKER_PATH, import.meta.url), { type: 'module' }),
    name: 'OnnxService',
    overrideKey: 'onnx',
}

/**
 * Request number no run holds, so progress arriving outside a run is attributed to none.
 */
const NO_ACTIVE_RUN = -1

const SCOPE = 'OnnxService'

export default abstract class GenericOnnxService extends GenericService implements OnnxService {
    /** Request number of the run in progress, or {@link NO_ACTIVE_RUN}. */
    protected _activeRunNumber = NO_ACTIVE_RUN
    protected _isRunInProgress = false
    /**
     * Names of the models the worker holds, as the worker last reported them. The worker is the
     * authority; this mirrors its answer so a caller can read the list without a commission.
     */
    protected _loadedModels = [] as string[]
    protected _modelState: LoadingState = 'not_loaded'
    protected _progress = {
        complete: 0,
        target: 0,
    }
    /**
     * Directory the ONNX runtime's files are served from, which is also where a model file is looked
     * for. Resolved by {@link setupWorker}, so it is set from construction onwards.
     */
    protected _rootPath = ''

    /**
     * @param config - Where the ONNX runtime's WebAssembly files are served from (optional; a folder called `onnx` beside the document by default).
     * @param source - Which worker to drive (optional; this package's generic ONNX worker by default). A subclass shipping a worker of its own supplies it here, so that the worker, the override key a host registers a replacement under and the service's own asset name describe one thing rather than three.
     */
    constructor (config?: { rootPath?: string }, source: OnnxWorkerSource = DEFAULT_WORKER) {
        if (!window.__EPICURRENTS__?.RUNTIME) {
            Log.error(`Reference to core application runtime was not found.`, SCOPE)
        }
        const overrideWorker = window.__EPICURRENTS__?.RUNTIME?.getWorkerOverride(source.overrideKey)
        // The factory is the subclass's own, so the worker file is resolved against the module that
        // ships it. A path resolved here would be resolved against this module, which is in this
        // package — and a subclass in another package has its worker beside its own build output.
        const worker = overrideWorker ? overrideWorker : source.createWorker()
        super(source.name, worker)
        worker.addEventListener('message', (message: MessageEvent) => {
            void this.handleWorkerResponse(message as WorkerResponse)
        })
        // Set up a map for initialization waiters.
        this._initWaiters('init')
        // Nothing awaits the constructor, so the setup is awaited through `initialSetupPromise`
        // instead; a rejection would otherwise be unhandled rather than reported.
        void this.setupWorker(config)
    }

    get initialSetupPromise () {
        if (!this._waiters.get('init')) {
            return Promise.resolve(true)
        }
        return this.awaitAction('init') as Promise<boolean>
    }

    get isRunInProgress () {
        return this._isRunInProgress
    }
    protected set isRunInProgress (value: boolean) {
        if (value === this._isRunInProgress) {
            return
        }
        this._setPropertyValue('isRunInProgress', value)
    }

    get loadedModels () {
        return [...this._loadedModels]
    }

    get modelLoadedPromise () {
        if (!this._waiters.get('load')) {
            return Promise.resolve(true)
        }
        return this.awaitAction('load') as Promise<boolean>
    }

    get modelState () {
        return this._modelState
    }
    protected set modelState (value: LoadingState) {
        this._setPropertyValue('modelState', value)
    }

    get rootPath () {
        return this._rootPath
    }

    get runProgress () {
        return this._progress.target ? this._progress.complete/this._progress.target : 0
    }

    /**
     * Record the progress a run has reported and tell everyone watching.
     *
     * Progress carries the request number of the run that produced it, because a cancelled run's
     * last message can arrive after the run that replaced it has started: crediting it would move the
     * new run's progress by the old run's count.
     * @param complete - Number of samples the run has completed.
     * @param rn - Request number of the run reporting.
     */
    protected _updateProgress (complete: number, rn: number) {
        if (rn !== this._activeRunNumber) {
            Log.debug(`Discarding progress from run #${rn}, which is no longer the active run.`, SCOPE)
            return
        }
        const prevProgress = this.runProgress
        this._progress.complete = complete
        this._relayProgress()
        this.dispatchPropertyChangeEvent('runProgress', this.runProgress, prevProgress)
    }

    /**
     * Zero the counters one run is measured by, and report the progress as none.
     *
     * Separate from {@link resetProgress}, which is the caller's way of discarding everything a
     * service has done so far. A run starts by clearing the counters of the run before it, and a
     * subclass that gives the public reset a wider meaning — unloading its results, forgetting which
     * part of a recording it has covered — must not have that meaning invoked by the start of each
     * run it performs itself.
     */
    protected _resetRunProgress () {
        const prevProgress = this.runProgress
        this._progress.complete = 0
        this._progress.target = 0
        this._relayProgress()
        this.dispatchPropertyChangeEvent('runProgress', this.runProgress, prevProgress)
    }

    /** Hand the current progress to every watcher of the `run` action. */
    protected _relayProgress () {
        for (const watcher of this._actionWatchers) {
            if (watcher.actions.includes('run')) {
                watcher.handler({ ...this._progress, action: 'run', update: 'progress' })
            }
        }
    }

    async cancelRun () {
        if (!this._isRunInProgress) {
            return false
        }
        this.isRunInProgress = false
        this._notifyWaiters('run', false)
        Log.debug(`Cancelling the ongoing ONNX run.`, SCOPE)
        const commission = this._commissionWorker('cancel')
        try {
            const response = await commission.promise as boolean
            this.resetProgress()
            return response
        } catch (e: unknown) {
            // The worker answers a cancel it cannot perform with a failure, which arrives here as a
            // rejection. The interface promises a boolean, so it is reported rather than thrown.
            Log.warn(`Cancelling the ONNX run failed: ${e as string}`, SCOPE)
            this.resetProgress()
            return false
        }
    }

    /**
     * Route a message from the worker.
     *
     * Progress is answered here because it arrives unsolicited: it carries a request number so a
     * stale report can be told apart from a current one, but no commission of its own, so the
     * generic handler finds nothing to settle and would drop it.
     * @param message - The message from the worker.
     * @returns True if the message was handled, false otherwise.
     */
    async handleWorkerResponse (message: WorkerResponse) {
        const data = message.data
        if (!data?.action) {
            return false
        }
        if (data.action === 'progress') {
            this._updateProgress(data.complete as number, data.rn)
            return true
        }
        if (Array.isArray(data.models)) {
            // Every reply that changes which models are held carries the list, so the mirror is set
            // from the worker's own answer rather than inferred from what was asked for.
            this._setPropertyValue('loadedModels', data.models as string[])
        } else if (data.action === 'shutdown' && data.success) {
            this._setPropertyValue('loadedModels', [])
        }
        return await super._handleWorkerCommission(message)
    }

    async loadModel (path: string, properties?: OnnxModelProperties) {
        this.modelState = 'loading'
        // Set up a map for model loading waiters.
        this._initWaiters('load')
        const props = new Map<string, unknown>([['path', path]])
        // Only the properties the caller stated are sent. An absent one is resolved from the model's
        // own metadata in the worker, which cannot tell an omitted property from an empty one.
        if (properties?.dimensions?.length) {
            props.set('dimensions', properties.dimensions)
        }
        if (properties?.input) {
            props.set('input', properties.input)
        }
        if (properties?.name) {
            props.set('name', properties.name)
        }
        if (properties?.output) {
            props.set('output', properties.output)
        }
        const commission = this._commissionWorker('load-model', props)
        try {
            const response = await commission.promise as LoadModelResponse
            this.modelState = 'loaded'
            // Notify possible waiters that loading is done.
            this._notifyWaiters('load', true)
            return response
        } catch (e: unknown) {
            Log.error(`Loading the ONNX model from '${path}' failed: ${e as string}`, SCOPE)
            this.modelState = 'error'
            this._notifyWaiters('load', false)
            return false
        }
    }

    async unloadModel (model: string) {
        const commission = this._commissionWorker('unload-model', new Map([['model', model]]))
        try {
            return await commission.promise as boolean
        } catch (e: unknown) {
            Log.warn(`Unloading the ONNX model '${model}' failed: ${e as string}`, SCOPE)
            return false
        }
    }

    async setupWorker (config?: { rootPath?: string }): Promise<SetupWorkerResponse> {
        // Default to a folder called 'onnx' beside the document. The worker has no access to
        // window.location, so the path is resolved here and passed in the setup commission.
        const scriptPath = window.location.pathname
        const onnxDir = config?.rootPath || scriptPath.substring(0, scriptPath.lastIndexOf('/')) + '/onnx'
        // Held without a trailing slash, so a caller joining a file name to it with one separator
        // gets one. The worker adds the slash the runtime needs for its own files.
        // Recorded before the commission, so a caller that resolves a model path against it does not
        // have to wait for the worker to answer.
        this._rootPath = onnxDir.replace(/\/+$/, '')
        const commission = this._commissionWorker(
            'setup-worker',
            new Map([
                ['path', onnxDir],
            ])
        )
        try {
            // `SetupWorkerResponse` is `unknown` by design, so the reply is passed on as it came.
            const response = await commission.promise
            // Notify possible waiters that setup is done.
            this._notifyWaiters('init', true)
            return response
        } catch (e: unknown) {
            Log.error(`Setting up the ONNX worker failed: ${e as string}`, SCOPE)
            this._notifyWaiters('init', false)
            return false
        }
    }

    async pauseRun (duration?: number) {
        if (!this._isRunInProgress) {
            return false
        }
        this._initWaiters('pause')
        this.isRunInProgress = false
        Log.debug(`Pausing the ONNX run${ duration ? ` for ${duration} ms` : ''}.`, SCOPE)
        if (duration) {
            setTimeout(() => {
                void this.resumeRun()
            }, duration)
        }
        const commission = this._commissionWorker('pause')
        try {
            return await commission.promise as boolean
        } catch (e: unknown) {
            Log.warn(`Pausing the ONNX run failed: ${e as string}`, SCOPE)
            return false
        }
    }

    resetProgress () {
        if (this._isRunInProgress) {
            // Nothing awaits this method, so the cancel is left to complete on its own. The
            // properties below are cleared immediately either way, because a caller asking for a
            // reset is asking for the progress to read as none from here on.
            void this.cancelRun()
        }
        this._resetRunProgress()
    }

    async resumeRun () {
        if (this._isRunInProgress) {
            return false
        }
        this.isRunInProgress = true
        this._notifyWaiters('pause', true)
        Log.debug(`Resuming the ONNX run.`, SCOPE)
        const commission = this._commissionWorker('resume')
        try {
            return await commission.promise as boolean
        } catch (e: unknown) {
            // There was no paused run to resume, so the state set above was wrong.
            Log.warn(`Resuming the ONNX run failed: ${e as string}`, SCOPE)
            this.isRunInProgress = false
            return false
        }
    }

    async run (samples: Float32Array[] | OnnxRunSamples) {
        const request = Array.isArray(samples) ? { samples } as OnnxRunSamples : samples
        if (this._isRunInProgress) {
            Log.error(`There is already a run in progress.`, SCOPE)
            return []
        }
        if (this._modelState === 'loading') {
            await this.modelLoadedPromise
        }
        /*
         * What is loaded, rather than how the most recent load went. Several models can be held at
         * once, so a failed load of one says nothing about whether another is runnable, and
         * `modelState` describes only the last attempt.
         */
        if (!this._loadedModels.length) {
            Log.error(`Cannot run inference before a model has been successfully loaded.`, SCOPE)
            return []
        }
        if (request.model && !this._loadedModels.includes(request.model)) {
            Log.error(
                `Cannot run inference with model '${request.model}', which is not loaded ` +
                `(loaded: ${this._loadedModels.join(', ')}).`,
                SCOPE
            )
            return []
        }
        if (!request.samples.length) {
            Log.error(`Cannot run inference on an empty set of samples.`, SCOPE)
            return []
        }
        this._resetRunProgress()
        this._progress.target = request.samples.length
        this.isRunInProgress = true
        // Measure time for debug.
        const startTime = Date.now()
        Log.debug(`Starting a new ONNX run.`, SCOPE)
        this._initWaiters('run')
        const props = new Map<string, unknown>([['samples', request.samples]])
        if (request.model) {
            props.set('model', request.model)
        }
        if (request.samplingRates) {
            props.set('samplingRates', request.samplingRates)
        }
        const commission = this._commissionWorker('run', props)
        // Recorded before the first progress message can arrive, so none of this run's own progress
        // is discarded as stale.
        this._activeRunNumber = commission.rn
        try {
            // One commission spans the whole run, pauses included, so this resolves when the run is
            // complete rather than when it next stops.
            const response = await commission.promise as OnnxRunResults
            this._notifyWaiters('run', true)
            Log.debug(`ONNX run complete in ${((Date.now() - startTime)/1000).toFixed(1)} seconds.`, SCOPE)
            return response
        } catch (e: unknown) {
            // A cancel and a failure in the worker both arrive here. Either way the run produced no
            // results, and the interface promises an array rather than a throw.
            Log.error(`The ONNX run did not complete: ${e as string}`, SCOPE)
            this._notifyWaiters('run', false)
            return []
        } finally {
            this._activeRunNumber = NO_ACTIVE_RUN
            this.isRunInProgress = false
        }
    }
}
