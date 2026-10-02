/**
 * A stand-in for ONNX Runtime Web.
 *
 * A real `InferenceSession` compiles a model file and instantiates WebAssembly, so a test that used
 * one would be testing the runtime rather than this package. The double records what it was asked
 * for — the paths loaded, the tensors built, the feeds run — so a test can assert on the worker's
 * side of the contract: which tensor shape it built, which output it read, and in what order.
 * @package    epicurrents/onnx-service
 * @copyright  2026 Sampsa Lohi
 * @license    Apache-2.0
 */

/** One feed as the worker handed it to the session. */
export type RecordedRun = {
    /** Dimensions of the input tensor. */
    dims: number[]
    /** Name of the input tensor. */
    input: string
    /** The prepared sample, copied so a later reuse of the buffer cannot rewrite history. */
    values: number[]
}

export class FakeSession {
    /** Values the next `run` resolves with, keyed by output name; replaced per test as needed. */
    outputs: Record<string, { data: Float32Array }>
    /** Every feed this session has been run with. */
    runs = [] as RecordedRun[]
    /** When set, `run` rejects with this message instead of resolving. */
    failWith: string | null = null
    /** Was `release` called. */
    released = false

    constructor (
        readonly inputNames: string[],
        readonly outputNames: string[],
        readonly inputMetadata: { isTensor: boolean, name: string, shape?: (number | string)[] }[],
        outputs?: Record<string, { data: Float32Array }>,
    ) {
        this.outputs = outputs ?? { [outputNames[0]]: { data: new Float32Array([0.25, 0.75]) } }
    }

    release () {
        this.released = true
        return Promise.resolve()
    }

    run (feeds: Record<string, { data: Float32Array, dims: number[] }>) {
        const input = Object.keys(feeds)[0]
        this.runs.push({
            dims: [...feeds[input].dims],
            input,
            values: Array.from(feeds[input].data),
        })
        if (this.failWith) {
            return Promise.reject(new Error(this.failWith))
        }
        return Promise.resolve(this.outputs)
    }
}

/** State of the double a test reads and rewrites between cases. */
export const ORT = {
    /** The runtime's environment, whose `wasm.wasmPaths` the setup commission writes. */
    env: { wasm: { wasmPaths: '' } },
    /** Model paths `InferenceSession.create` has been called with, in order. */
    created: [] as string[],
    /** When set, `create` rejects with this message. */
    failCreateWith: null as string | null,
    /** The session `create` resolves with. A test replaces it to change the model's shape or output. */
    session: new FakeSession(
        ['imageinput'],
        ['softmax'],
        [{ isTensor: true, name: 'imageinput', shape: [1, 1, 4, 1] }],
    ),
    /**
     * When set, `create` resolves with the session this returns for the path instead of the single
     * one above. For a case about several models being held at once, where each has to be told apart
     * by what it was run with and whether it was released.
     */
    sessionFor: null as ((path: string) => FakeSession) | null,
}

/** Put the double back to its starting state, so one test cannot carry into the next. */
export const resetOrt = () => {
    ORT.env.wasm.wasmPaths = ''
    ORT.created.length = 0
    ORT.failCreateWith = null
    ORT.sessionFor = null
    ORT.session = new FakeSession(
        ['imageinput'],
        ['softmax'],
        [{ isTensor: true, name: 'imageinput', shape: [1, 1, 4, 1] }],
    )
}

/**
 * Hand out a distinct session per model path, so a run can be traced to the model it actually went
 * through and a release to the session that held it.
 *
 * Each session reports under its own output name, because two models need not agree on one. A double
 * giving them a shared name lets a case that loads both pass while only one of them could actually be
 * run: the other is loaded, never run, and its output name never read.
 * @param models - Per path: the probability pair its inference answers with, and the output tensor name it reports under (default `softmax`).
 * @returns The sessions by path, for a test to read what each was run with.
 */
export const sessionsPerPath = (models: Record<string, { output?: string, probabilities: number[] }>) => {
    const sessions = new Map<string, FakeSession>()
    for (const [path, spec] of Object.entries(models)) {
        const output = spec.output ?? 'softmax'
        sessions.set(path, new FakeSession(
            ['imageinput'],
            [output],
            [{ isTensor: true, name: 'imageinput', shape: [1, 1, 4, 1] }],
            { [output]: { data: new Float32Array(spec.probabilities) } },
        ))
    }
    ORT.sessionFor = (path: string) => {
        const session = sessions.get(path)
        if (!session) {
            throw new Error(`The test defined no session for '${path}'.`)
        }
        return session
    }
    return sessions
}

/** The module shape `vi.mock('onnxruntime-web', …)` installs. */
export const ortModule = () => ({
    env: ORT.env,
    InferenceSession: {
        create: (path: string) => {
            ORT.created.push(path)
            if (ORT.failCreateWith) {
                return Promise.reject(new Error(ORT.failCreateWith))
            }
            return Promise.resolve(ORT.sessionFor ? ORT.sessionFor(path) : ORT.session)
        },
    },
    Tensor: class {
        constructor (readonly data: Float32Array, readonly dims: number[]) {}
    },
})
