# @epicurrents/onnx-service

ONNX model inference for the [Epicurrents](https://github.com/epicurrents) viewer, in a worker of its own.

[GenericOnnxService](src/GenericOnnxService.ts) and [OnnxWorker](src/workers/OnnxWorker.ts) run ONNX models over batches of samples, reporting progress and answering pause, resume and cancel in between. They know about sessions, tensors and runs; they know nothing about biosignals, and nothing about any particular model. A package integrating one extends them — see [Extending it for a model](#extending-it-for-a-model).

## What this package does not ship

**Models, and the files they are loaded from.** A deployment serves the model files from the directory it configures as the ONNX root, alongside the ONNX Runtime Web WebAssembly files. Nothing here carries weights, names a model, or fetches anything from anywhere but the host.

## Using the generic service

```ts
import { GenericOnnxService } from '@epicurrents/onnx-service'

class MyOnnxService extends GenericOnnxService {}

const service = new MyOnnxService({ rootPath: '/assets/onnx' })
await service.initialSetupPromise
await service.loadModel('/assets/onnx/my-model.onnx')
const results = await service.run([sampleA, sampleB])
```

Several models can be loaded at once and all of them stay resident, so the runtime is instantiated once however many are in use and switching between them creates no session:

```ts
await service.loadModel('/assets/onnx/detector.onnx', { name: 'detector' })
await service.loadModel('/assets/onnx/classifier.onnx', { name: 'classifier' })
const results = await service.run({ model: 'detector', samples })
await service.unloadModel('detector')
```

A run naming no model is answered by the only one loaded, and refused once several are — answering with whichever arrived last would make the result depend on load order. `loadedModels` reports what the worker holds, and loading over a name already held replaces that model and releases the session it replaces.

`loadModel` takes the model's input and output tensor names and its input shape as an optional second argument. Left out, they are resolved from the model's own metadata, with a symbolic dimension taken as 1 — which is right for a batch dimension and a guess anywhere else, so a model carrying one of its own states its shape. A model whose shape resolves to nothing is refused rather than run on an invented one.

One `run` commission covers a run from start to finish however many pauses it spans, so the promise it returns resolves when the run has finished rather than when it next stops. A cancel resolves it with no results.

## Extending it for a model

A model whose input needs preparing — filtering, resampling, rescaling — subclasses `OnnxWorker` and overrides `_prepareSample`, which runs in the worker because it runs once per sample and the samples of a recording number in the thousands. The subclass ships its own worker entry, and its service passes a factory for it:

```ts
import { GenericOnnxService, OnnxWorker } from '@epicurrents/onnx-service'

class MyWorker extends OnnxWorker {
    protected override _prepareSample (sample, samplingRate, index, model) {
        return prepare(sample, samplingRate)
    }
}

class MyService extends GenericOnnxService {
    constructor (config) {
        super(config, { createWorker, name: 'MyService', overrideKey: 'my-models' })
    }
}
```

The factory has to come from the extending package: a worker file is resolved against the module that ships it, and this package's module is not where that worker lives. A preparation returning a string instead of a sample fails the run with that string as the reason, and a prepared sample of the wrong length is refused naming both lengths.

## Layout

```
src/
  GenericOnnxService.ts   # extends GenericService — commissions the worker, tracks run progress
  index.ts                # public exports
  onnx.worker.ts          # the worker entry
  types.ts                # the public types, also at @epicurrents/onnx-service/types
  workers/
    OnnxWorker.ts         # extends BaseWorker — the sessions, the run loop, pause and cancel
```

## Scripts

- `npm run build` — build the `dist/` output consumers import and the standalone worker bundle in `umd/`.
- `npm test` — type-check the test suite, then run it.
- `npm run lint` — lint `src/` against the family rule set.
- `npm run typecheck` — type-check `src/` without emitting.

For the architecture, the commission vocabulary and the load-bearing contracts, see [AGENTS.md](AGENTS.md). Open and deferred work is in [ROADMAP.md](ROADMAP.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
