/**
 * ONNX worker. Runs inference with an ONNX Runtime Web session over a batch of samples, one sample
 * at a time, reporting progress as it goes and answering pause, resume and cancel in between.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

import * as ort from 'onnxruntime-web'
import { BaseWorker } from '@epicurrents/core/workers'
import { SETTINGS } from '@epicurrents/core'
import type { ClonableAppSettings, WorkerMessage } from '@epicurrents/core/types'
import { sleep } from '@epicurrents/core/util'
import { Log } from 'scoped-event-log'
import type { OnnxModelProperties, OnnxRunProgress, OnnxRunResults } from '#types'

const SCOPE = 'OnnxWorker'

/** A loaded model: its session, and how its input and output tensors are named and shaped. */
type LoadedModel = Required<OnnxModelProperties> & {
    session: ort.InferenceSession
}

/** State of a run in progress, which outlives a pause. */
type ActiveRun = {
    /** Is the loop allowed to process the next sample; false while paused. */
    continue: boolean
    /** Is a loop currently driving this run, so a second resume does not start another. */
    driving: boolean
    /** The model this run is going through, held so a later load cannot change it mid-run. */
    model: LoadedModel
    /** The open `run` commission, answered once every sample is complete. */
    msgData: WorkerMessage['data']
    /** Inference output per sample, `null` where the sample has not been processed or failed. */
    results: OnnxRunResults
    /** Index of the next sample to process. */
    sampleIdx: number
    samples: Float32Array[]
    samplingRates: number[] | undefined
    /** Per-sample outcome, `null` until processed. */
    success: (boolean | null)[]
}

export class OnnxWorker extends BaseWorker {
    /*
     * The entries are unbound because `handleMessage` binds the handler it dispatches to, which is
     * also what lets a subclass override one of these without re-registering it.
     */
    /* eslint-disable @typescript-eslint/unbound-method */
    protected _actionMap = new Map<string, (message: WorkerMessage['data']) => Promise<boolean>>([
        ['cancel', this.cancel],
        ['load-model', this.loadModel],
        ['pause', this.pause],
        ['reset-network', this.resetNetwork],
        ['resume', this.resume],
        ['run', this.run],
        ['setup-worker', this.setupWorker],
        ['shutdown', this.shutdown],
        ['unload-model', this.unloadModel],
        ['update-settings', this.updateSettings],
    ])
    /* eslint-enable @typescript-eslint/unbound-method */
    /**
     * The loaded models by name. All of them stay resident, so the runtime is instantiated once
     * however many are in use and switching between them creates no session.
     */
    protected _models = new Map<string, LoadedModel>()
    protected _run: ActiveRun | null = null

    /**
     * Drive the run from its current sample to either its end or the next pause.
     *
     * The run commission is answered here and only here, which is why a pause leaves it open: one
     * `run` commission covers a run from its start to its end, however many pauses it spans, so a
     * caller awaiting it is told the run finished when it finished rather than when it stopped. A
     * cancel answers it too, as a failure, since a caller awaiting a run that will not finish would
     * otherwise wait for the life of the service.
     *
     * Nothing is allowed to propagate out of here. The loop is reached from `run` and from `resume`,
     * both of which have already answered a commission of their own by the time they call it, so a
     * throw would reach {@link BaseWorker.handleMessage} and have it answer that same commission a
     * second time.
     * @returns True when the run is complete or paused, false when it failed.
     */
    protected async _drive (): Promise<boolean> {
        const run = this._run
        if (!run || run.driving) {
            return false
        }
        // The run's own model, not whichever is loaded now: a load arriving mid-run cannot move a run
        // already under way onto a different model.
        const model = run.model
        run.driving = true
        try {
            const expected = model.dimensions.reduce((total, dim) => total*dim, 1)
            while (run.sampleIdx < run.samples.length) {
                if (!run.continue) {
                    // Paused. The commission stays open and the next resume continues from here.
                    return true
                }
                const index = run.sampleIdx
                let prepared: Float32Array | string
                try {
                    prepared = this._prepareSample(
                        run.samples[index], run.samplingRates?.[index], index, model.name
                    )
                } catch (e: unknown) {
                    prepared = e instanceof Error ? e.message : String(e)
                }
                if (typeof prepared === 'string') {
                    return this._failRun(`preparing sample #${index} failed: ${prepared}`)
                }
                if (prepared.length !== expected) {
                    // A length mismatch is the same for every sample of the batch, so it fails the
                    // run rather than each sample in turn with the same message.
                    return this._failRun(
                        `sample #${index} has ${prepared.length} values where input '${model.input}' of ` +
                        `shape [${model.dimensions.join(', ')}] takes ${expected}`
                    )
                }
                try {
                    const result = await model.session.run({
                        [model.input]: new ort.Tensor(prepared, model.dimensions),
                    })
                    const output = result[model.output]
                    if (!output) {
                        throw new Error(`the model returned no output named '${model.output}'`)
                    }
                    run.results[index] = output.data
                    run.success[index] = true
                } catch (e: unknown) {
                    Log.error(`Running inference on sample #${index} failed.`, SCOPE, e as Error)
                    run.success[index] = false
                }
                run.sampleIdx++
                this._postMessage({
                    action: 'progress',
                    complete: run.sampleIdx,
                    // The run's own request number, so progress from a cancelled run cannot be
                    // credited to the one that replaced it.
                    rn: run.msgData.rn,
                    success: [...run.success],
                } as WorkerMessage['data'] & OnnxRunProgress)
                // Yield a macrotask so a pause or cancel posted meanwhile is handled before the next
                // sample. Without the yield the loop holds the thread to the end of the batch and
                // neither can take effect at all.
                await sleep(0)
            }
            if (this._run !== run) {
                /*
                 * A cancel or a shutdown arriving while the last inference was in flight discarded
                 * this run and answered its commission itself. Without this check the loop would
                 * reach its completion reply anyway and answer the same commission a second time,
                 * reporting a run that was cancelled as one that succeeded.
                 */
                return false
            }
            this._success(run.msgData, { result: run.results })
            this._resetRun()
            return true
        } catch (e: unknown) {
            const reason = e instanceof Error ? e.message : String(e)
            Log.error(`The ONNX run failed: ${reason}`, SCOPE, e as Error)
            return this._failRun(reason)
        } finally {
            if (this._run === run) {
                run.driving = false
            }
        }
    }

    /**
     * Answer the active run's commission as a failure and discard the run.
     * @param reason - What went wrong, as the second half of a sentence.
     * @returns False, so a caller can return it directly.
     */
    protected _failRun (reason: string) {
        const run = this._run
        if (!run) {
            return false
        }
        this._resetRun()
        return this._failure(run.msgData, `The ONNX run failed because ${reason}.`)
    }

    /**
     * Prepare one sample for the model's input tensor.
     *
     * The identity by default: a generic model is handed the samples as they were given. A model
     * whose training pipeline filtered, resampled or rescaled the signal overrides this and does the
     * same here, in the worker, because the preparation is per sample and the samples number in the
     * thousands.
     * @param sample - The sample as the caller gave it.
     * @param _samplingRate - Sampling rate of the sample in Hz, or undefined when the run carried none.
     * @param _index - Index of the sample within the run.
     * @param _model - Name the model being run is held under, for a worker that holds models wanting different preparation.
     * @returns The prepared sample, or a string naming why it cannot be prepared, which fails the run.
     */
    protected _prepareSample (
        sample: Float32Array,
        _samplingRate: number | undefined,
        _index: number,
        _model: string
    ): Float32Array | string {
        return sample
    }

    /**
     * Release an inference session, reporting rather than propagating a failure to do so.
     *
     * A session that will not release must not stop the operation that is discarding it: the model is
     * already out of the map either way, and the alternative to leaking its memory is refusing to
     * load or unload anything.
     * @param session - The session to release.
     */
    protected async _release (session: ort.InferenceSession) {
        try {
            await session.release()
        } catch (e: unknown) {
            Log.error(`Releasing an ONNX session failed.`, SCOPE, e as Error)
        }
    }

    /** Discard the active run, releasing the samples and results it holds. */
    protected _resetRun () {
        this._run = null
    }

    /**
     * Resolve how the loaded session's tensors are named and shaped, from the properties the
     * commission carried and the session's own metadata where it carried none.
     *
     * A symbolic dimension resolves to 1, which is what a batch dimension means and a guess
     * anywhere else; a model with one of its own therefore states its shape in the commission. A
     * shape that resolves to nothing is refused rather than invented, because a tensor built on a
     * guessed shape runs without error and returns an answer about something else.
     * @param session - The session just created.
     * @param properties - Properties the `load-model` commission carried.
     * @returns The resolved model, or a string naming why it could not be resolved.
     */
    protected _resolveModel (
        session: ort.InferenceSession,
        name: string,
        properties: OnnxModelProperties
    ): LoadedModel | string {
        const input = properties.input || session.inputNames[0]
        const output = properties.output || session.outputNames[0]
        if (!input) {
            return `the model declares no input tensor and the commission named none`
        }
        if (!output) {
            return `the model declares no output tensor and the commission named none`
        }
        let dimensions = properties.dimensions
        if (dimensions?.length && dimensions.some(dim => !Number.isInteger(dim) || dim < 1)) {
            // Refused here rather than left to the per-sample length check, which would report the
            // same mismatch once per sample of every run and name the shape rather than the mistake.
            return `the dimensions given, [${dimensions.join(', ')}], are not all positive whole numbers`
        }
        if (!dimensions?.length) {
            const meta = session.inputMetadata?.find(entry => entry.name === input)
            dimensions = meta?.isTensor
                         ? meta.shape.map(dim => {
                             return (typeof dim === 'number' && dim > 0) ? dim : 1
                         })
                         : []
        }
        if (!dimensions.length) {
            return `the model declares no shape for input '${input}' and the commission gave no dimensions`
        }
        return { dimensions, input, name, output, session }
    }

    /**
     * Resolve which loaded model a run should go through.
     *
     * A run that names none is answered by the only model loaded, so the single-model case needs no
     * name. It is refused once several are loaded rather than answered by the one loaded last, which
     * would make the result depend on the order the models happened to arrive in.
     * @param name - Name the run gave, if any.
     * @returns The model, or a string naming why none could be chosen.
     */
    protected _selectModel (name: string | undefined): LoadedModel | string {
        if (name !== undefined) {
            const named = this._models.get(name)
            if (!named) {
                const loaded = this._models.size
                               ? `loaded: ${[...this._models.keys()].join(', ')}`
                               : `no model is loaded`
                return `No model named '${name}' is loaded (${loaded}).`
            }
            return named
        }
        if (!this._models.size) {
            return `No model has been loaded yet.`
        }
        if (this._models.size > 1) {
            return `This run named no model, and ${[...this._models.keys()].join(', ')} are all loaded.`
        }
        return [...this._models.values()][0]
    }

    /**
     * Cancel the active run, discarding its progress and results.
     * @param msgData - Data property from the message to the worker.
     */
    // Answering two commissions needs no await, but the signature is the action map's.
    // eslint-disable-next-line @typescript-eslint/require-await
    async cancel (msgData: WorkerMessage['data']) {
        const run = this._run
        if (!run) {
            return this._failure(msgData, `There is no run to cancel.`)
        }
        run.continue = false
        this._resetRun()
        // The cancelled run's own commission is answered first: its caller is still awaiting it, and
        // a cancel that leaves it open trades a stopped run for a wedged one.
        this._failure(run.msgData, `The run was cancelled.`)
        return this._success(msgData, { result: true })
    }

    /**
     * Load the model the commission names and resolve its tensor properties.
     * @param msgData - Data property from the message to the worker.
     */
    async loadModel (msgData: WorkerMessage['data']) {
        const data = this._validate(
            msgData as WorkerMessage['data'] & {
                dimensions?: number[]
                input?: string
                name?: string
                output?: string
                path: string
            },
            {
                dimensions: 'Array?',
                input: 'String?',
                name: 'String?',
                output: 'String?',
                path: 'String',
            }
        )
        if (!data) {
            return false
        }
        const name = data.name || data.path
        if (this._run?.model.name === name) {
            // Replacing the session a run is going through would leave it running against a released
            // one. Another model can be loaded while a run is under way; this one cannot.
            return this._failure(msgData, `Cannot replace model '${name}' while it has a run in progress.`)
        }
        let session: ort.InferenceSession
        try {
            session = await ort.InferenceSession.create(data.path)
        } catch (e: unknown) {
            Log.error(`Failed to load the ONNX model from '${data.path}'.`, SCOPE, e as Error)
            return this._failure(msgData, `Loading the model from '${data.path}' failed.`)
        }
        const model = this._resolveModel(session, name, {
            dimensions: data.dimensions,
            input: data.input,
            output: data.output,
        })
        if (typeof model === 'string') {
            await this._release(session)
            return this._failure(msgData, `Cannot run the model at '${data.path}': ${model}.`)
        }
        // A load over a name already held replaces it, and the session it replaces is released rather
        // than dropped: nothing else holds a reference, so its memory would stay allocated for the
        // life of the worker.
        const replaced = this._models.get(name)
        if (replaced) {
            await this._release(replaced.session)
        }
        this._models.set(name, model)
        Log.debug(
            `ONNX model '${name}' loaded, running input '${model.input}' of shape ` +
            `[${model.dimensions.join(', ')}] into output '${model.output}'.`,
            SCOPE
        )
        return this._success(msgData, { result: true, models: [...this._models.keys()] })
    }

    /**
     * Pause the active run after the sample it is on.
     * @param msgData - Data property from the message to the worker.
     */
    // Setting a flag needs no await, but the signature is the action map's.
    // eslint-disable-next-line @typescript-eslint/require-await
    async pause (msgData: WorkerMessage['data']) {
        if (!this._run?.continue) {
            return this._failure(msgData, `There is no running session to pause.`)
        }
        this._run.continue = false
        return this._success(msgData, { result: true })
    }

    /**
     * Resume a paused run from the sample it stopped at.
     * @param msgData - Data property from the message to the worker.
     */
    async resume (msgData: WorkerMessage['data']) {
        const run = this._run
        if (!run) {
            return this._failure(msgData, `There is no paused session to resume.`)
        }
        if (run.continue) {
            return this._failure(msgData, `The run is already in progress.`)
        }
        run.continue = true
        // Answered before the loop is driven, so the reply does not wait out the rest of the run.
        const result = this._success(msgData, { result: true })
        await this._drive()
        return result
    }

    /**
     * Run inference over the samples the commission carries.
     *
     * The commission is answered when the last sample is complete, which a pause postpones and a
     * cancel turns into a failure.
     * @param msgData - Data property from the message to the worker.
     */
    async run (msgData: WorkerMessage['data']) {
        const data = this._validate(
            msgData as WorkerMessage['data'] & {
                model?: string
                samples: Float32Array[]
                samplingRates?: number[]
            },
            {
                model: 'String?',
                samples: 'Array',
                samplingRates: 'Array?',
            }
        )
        if (!data) {
            return false
        }
        const model = this._selectModel(data.model)
        if (typeof model === 'string') {
            return this._failure(msgData, model)
        }
        if (this._run) {
            return this._failure(msgData, `There is already a run in progress.`)
        }
        if (!data.samples.length) {
            return this._failure(msgData, `Cannot run inference on an empty set of samples.`)
        }
        if (data.samplingRates && data.samplingRates.length !== data.samples.length) {
            return this._failure(
                msgData,
                `Received ${data.samplingRates.length} sampling rates for ${data.samples.length} samples.`
            )
        }
        this._run = {
            continue: true,
            driving: false,
            model,
            msgData,
            // A fresh array per sample rather than one shared fill value: `fill` with an object
            // stores the same reference in every slot, so each result would overwrite the last.
            results: new Array(data.samples.length).fill(null) as OnnxRunResults,
            sampleIdx: 0,
            samples: data.samples,
            samplingRates: data.samplingRates,
            success: new Array(data.samples.length).fill(null) as (boolean | null)[],
        }
        return await this._drive()
    }

    /**
     * Point the ONNX runtime at the directory its WebAssembly files are served from.
     *
     * The worker cannot read the document's location, so the host resolves the path and passes it
     * here. Until it does, the runtime resolves its files against the document's own base.
     *
     * The trailing slash is load-bearing and is added here rather than asked of the caller, because
     * what it does is invisible from the outside and different for each of the two files the runtime
     * fetches. The runtime treats this value as a prefix of the WebAssembly binary's name by
     * concatenation, so `/app/onnx` asks for `/app/onnxort-wasm-….wasm`; and it resolves the glue
     * module against it as a URL, so the same value asks for it in `/app`, the directory above.
     * Neither failure names the path, and the service that supplied it has no way to tell that the
     * runtime never loaded.
     * @param msgData - Data property from the message to the worker.
     */
    // Assigning a path needs no await, but the signature is the action map's.
    // eslint-disable-next-line @typescript-eslint/require-await
    async setupWorker (msgData: WorkerMessage['data']) {
        const data = this._validate(msgData as WorkerMessage['data'] & { path: string }, { path: 'String' })
        if (!data) {
            return false
        }
        ort.env.wasm.wasmPaths = data.path.replace(/\/+$/, '') + '/'
        return this._success(msgData)
    }

    /**
     * Release the session and close this worker.
     * @param msgData - Data property from the message to the worker.
     */
    async shutdown (msgData: WorkerMessage['data']) {
        const run = this._run
        if (run) {
            run.continue = false
            this._resetRun()
            this._failure(run.msgData, `The service was shut down.`)
        }
        // Every session, not only the one most recently loaded: the caller awaits this commission
        // before releasing anything of its own, and a session left behind here outlives the worker's
        // last reference to it.
        for (const model of this._models.values()) {
            await this._release(model.session)
        }
        this._models.clear()
        const result = this._success(msgData)
        this._close()
        return result
    }

    /**
     * Release a loaded model and forget it.
     * @param msgData - Data property from the message to the worker.
     */
    async unloadModel (msgData: WorkerMessage['data']) {
        const data = this._validate(msgData as WorkerMessage['data'] & { model: string }, { model: 'String' })
        if (!data) {
            return false
        }
        const model = this._models.get(data.model)
        if (!model) {
            return this._failure(msgData, `No model named '${data.model}' is loaded.`)
        }
        if (this._run?.model.name === data.model) {
            return this._failure(msgData, `Cannot unload model '${data.model}' while it has a run in progress.`)
        }
        this._models.delete(data.model)
        await this._release(model.session)
        return this._success(msgData, { result: true, models: [...this._models.keys()] })
    }

    /**
     * Apply a settings snapshot relayed by the service.
     * @param msgData - Data property from the message to the worker.
     */
    // Applying a snapshot needs no await, but the signature is the action map's.
    // eslint-disable-next-line @typescript-eslint/require-await
    async updateSettings (msgData: WorkerMessage['data']) {
        const data = this._validate(msgData, { settings: 'Object' })
        if (!data) {
            return false
        }
        SETTINGS.applySnapshot(data.settings as ClonableAppSettings)
        return this._success(msgData)
    }
}
export default OnnxWorker
