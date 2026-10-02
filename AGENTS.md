# Epicurrents ONNX service — instructions and architecture notes for AI coding assistants

This package runs ONNX models in a worker. Read [README.md](README.md) first for what it is and how a consumer drives it; this file covers what a change to it has to respect.

## What this package is

The generic half of ONNX inference, and the line it holds is the thing to keep.

[GenericOnnxService](src/GenericOnnxService.ts) and [OnnxWorker](src/workers/OnnxWorker.ts) know about ONNX sessions, tensors, batches and progress. They know nothing about biosignals: they take `Float32Array` samples and return whatever the model's output tensor holds. They know nothing about any particular model either — no model is named anywhere in this package, and none should be.

What a model needs beyond that — how a recording is cut into the samples it takes, how those samples are prepared, what the numbers coming back mean — belongs to whatever package integrates that model, which extends the two classes above. The seams it extends through are listed under [Extension points](#extension-points) and are covered by [tests/extensionPoints.test.ts](tests/extensionPoints.test.ts), because nothing in this package overrides them.

## Repository orientation

| Path | What lives there |
|---|---|
| src/GenericOnnxService.ts | The main-thread half: commissions, run progress, the state machine around a run |
| src/workers/OnnxWorker.ts | The worker half: the sessions, the run loop, pause, resume, cancel, shutdown |
| src/onnx.worker.ts | Worker entry — installs `onmessage` and hands every message to `OnnxWorker` |
| src/types.ts | The public types, exported as `@epicurrents/onnx-service/types` |
| tests/onnxDouble.ts | A stand-in for ONNX Runtime Web that records what it was asked for |
| tests/loopback.ts | A `Worker` that runs the real worker on this thread, so the two halves are tested against each other |
| tests/extensionPoints.test.ts | The seams an extending package uses, which nothing here overrides |

## Build, test, typecheck

```bash
npm run build       # umd/ worker bundles, then dist/ and its declarations
npm test            # tsc over the suite, then vitest
npm run typecheck   # tsc over src/ only
npm run lint        # the family ESLint rule set; zero problems is the expected state
```

### Two build outputs, and the worker is a file either way

Every other package in the family inlines its worker into `dist/` through Vite's `?worker&inline`. This one does not, and must not: the ONNX runtime fetches its WebAssembly at run time from a path the host supplies, and an inlined worker would carry tens of megabytes of it as base64 for nothing. So `dist/` carries `onnx.worker.js` as a file beside the service, resolved through `new URL(path, import.meta.url)`, and `umd/` carries the self-contained bundle a host can serve itself.

The path is held in a constant rather than written at the construction site, so the bundler does not rewrite it. A consumer whose bundler flattens `dist/` therefore registers a worker factory instead, under the key the service names — `onnx` for this package's own.

Rebuild both outputs together after any change to shared code. The worker bundle and the main thread can disagree about a message shape while every type-check passes.

## Load-bearing contracts

**The ONNX root path must end in a slash by the time it reaches the runtime, and `setupWorker` in the worker is where that happens.** The runtime concatenates the value onto the WebAssembly binary's file name, and separately resolves the glue module against it as a URL. Without the slash the first asks for a file that does not exist and the second asks in the directory above. Neither failure names the path, and the service that supplied it cannot tell that the runtime never loaded. The service's own `rootPath` is held *without* the slash, so a caller joining a model file name to it gets one separator.

**One `run` commission spans a run from its start to its end, however many pauses it covers.** The worker answers it when the last sample is complete, which is why a pause leaves it open and a cancel answers it as a failure. Answering it on a pause would resolve the caller's promise with partial results and call the run finished. Leaving it unanswered on a cancel would leave the caller waiting for the life of the service.

**One worker holds every model of its family, and the runtime is instantiated once for all of them.** `load-model` adds to a map keyed by the name the commission gives, and a `run` names which model to use; nothing is swapped out to make room. That is what keeps the cost of the ONNX runtime — a 23 MB WebAssembly module instantiated per worker, and the latency of instantiating it — paid once however many models are in use, and what makes switching between two models free rather than a session rebuild. Two consequences hold it up. A load over a name already held **releases the session it replaces**, because nothing else holds a reference and the memory would otherwise stay allocated for the life of the worker; the same goes for a session whose tensor shape cannot be resolved, and for every session at shutdown. And a run that names no model is answered by the only one loaded, but **refused once several are**, rather than by whichever arrived last — which would make a result depend on load order.

**A run holds its own model, not the worker's current one.** `ActiveRun` carries the resolved model, so a load arriving mid-run cannot move a run already under way onto a different one. The reverse direction is guarded too: a load or an unload naming the model a run is going through is refused, since replacing or releasing that session would leave the loop running against a released one. Loading or unloading *any other* model during a run is allowed, and is the point of holding several. Runs themselves stay serial — a second `run` is refused while one is under way, whichever models they name — because the worker is one thread, so two runs would interleave without finishing any sooner and each would need its own progress stream.

**`_prepareSample` is a property of the worker, not of a model, so a worker whose models want different preparation has to select it per model.** The seam is handed the name of the model being run for exactly that: a subclass holding one family can ignore it and prepare everything the same way, and one holding several dispatches on it. Overriding per worker instead means a worker per family, and a worker is a whole ONNX runtime.

**A run's completion reply checks that the run is still the current one.** Every iteration of the loop yields the thread, so a cancel or a shutdown can arrive while the last inference is in flight — discard the run and answer its commission itself. The loop then reaches its completion reply with the samples exhausted and the pause flag still set, and answers the same commission a second time. Whichever reply the service reads first decides what the caller is told, so a cancelled run can be reported as a successful one.

**Every commission is answered, including the ones this worker has no use for.** `GenericService.shutdown` and `unload` await a commission before tearing anything down, so an unanswered `shutdown` does not degrade the service, it makes the service impossible to close. The action map is the list, and `BaseWorker.handleMessage` answers an unregistered action with an explicit failure rather than silence.

**`run` resets only the run counters, never the public `resetProgress`.** The public method is a caller's way of discarding everything the service has done, and a subclass may widen its meaning — to unloading its results, or forgetting which part of a recording it has covered. A run that called it would do that to itself on every pass. `_resetRunProgress` is the internal one.

**A detection annotation is placed unlocked.** A locked annotation cannot be removed through any path a resource offers, so locking the detections of one run would leave them on the recording for every run after it. They are found again by the `type` every one carries, so nothing is left behind by a service instance that has gone away.

**A refused model selection discards nothing, and a repeated one costs nothing.** `selectModel` resets the service — which unloads the detections and forgets what has been analysed — and everything that can refuse the selection is settled before it does. Resetting first would mean an unknown model name, or one that does not support the resource, costing the model actually in use its findings in order to refuse a switch that was never going to happen, and leaving it loaded. Selecting a model already held is the same ordering seen from the other side: the reset stands, because the detections belong to the model being switched away from, and no session is created, because the models of a family all stay resident.

**A preparation that cannot prepare a sample says so rather than returning something.** `_prepareSample` returns either a prepared sample or a string, and the string fails the whole run with that reason. A preparation that returned the sample unchanged when it could not do its work would reach the network with a distribution it never saw, and a network answers that with the same confidence it answers anything.

## The commission vocabulary

`OnnxWorker` answers ten actions: `cancel`, `load-model`, `pause`, `reset-network`, `resume`, `run`, `setup-worker`, `shutdown`, `unload-model`, `update-settings`. A subclass that adds one registers it with `extendActionMap`; one that changes an existing one overrides the method, because the map is bound at dispatch rather than at registration.

Replies carry their result under `result`, which is the key the generic commission handler in core resolves a commission's promise with. A reply that invents a key of its own resolves the promise with `undefined`, which reads as a successful run that produced nothing.

Progress is the one message with no commission of its own. It carries the run's request number so a report from a run that has been cancelled cannot be credited to the run that replaced it, and the service handles it before looking a commission up.

## Extension points

1. Subclass `OnnxWorker` and override `_prepareSample` if the model's input needs preparing. Preparation belongs in the worker: it runs per sample, and a recording's epochs number in the thousands. The seam is handed the model's name, so one worker can serve several models wanting different preparation.
2. Give that package a worker entry of its own, listed both in its `WORKERS` build list and in its `lib.entry` map. A worker built but not listed in both is published in one output and missing from the other.
3. Subclass `GenericOnnxService` and pass it an `OnnxWorkerSource`: a factory for that worker, an override key naming the extending package, and the service's own name. The factory must be the extending package's, because a worker file is resolved against the module that ships it.
4. Nothing is added here. No model, model family or extending package may be named in this package — that is what keeps it publishable on its own.

## Style and conventions

The family rules: 120-column soft cap on TypeScript, `@param` docstrings exempt; no hard-wrapped Markdown prose; `@package` / `@copyright` / `@license` on every source file; no change history in comments — state the invariant and what breaks if it is violated.

Class members: protected properties, constructor, getters and setters, protected methods, public methods, alphabetical within each group.

## Testing conventions

**The ONNX runtime is doubled, nothing else is.** A real `InferenceSession` compiles a model and instantiates WebAssembly, so a test using one tests the runtime. [tests/onnxDouble.ts](tests/onnxDouble.ts) records the paths loaded, the tensors built and the feeds run, so a case can assert on which shape the worker built and which output it read.

**The service is driven against the real worker.** [tests/loopback.ts](tests/loopback.ts) replaces the thread boundary with an event dispatch and nothing else. The defect worth catching here is a disagreement between the halves — a commission the worker will not accept, a reply under a key the service does not read — and a scripted double of either half hides it by construction, because it answers what the test author believed the other half wanted. The package's headline defect was exactly this: the service sent `load-model` without a property the worker required, and no model could ever be loaded.

**The worker yields a macrotask per sample**, so a fixed number of turns cannot be used to wait for work that was started rather than awaited. `waitFor` in the loopback module waits on a condition instead; a turn count that is enough today becomes a test that passes for the wrong reason as soon as a pass covers more epochs.

**A double refuses what the thing it stands in for refuses.** The resource double declines to remove a locked annotation, because the real one does; a double that removed it would report the clearing working on annotations no resource would let go of, which is the whole property under test. The same goes for the ONNX double's failure modes — a session that cannot be created, an inference that throws, a release that fails — each of which the worker has to answer rather than propagate.

**The extension seams are tested here, not left to whoever extends them.** Nothing in this package overrides `_prepareSample` or supplies a worker source, so without [tests/extensionPoints.test.ts](tests/extensionPoints.test.ts) both would be exercised only by a package downstream — which is the same as untested, as far as this one can tell. Its fixture worker records what its preparation was handed and can be told to refuse or to throw, and its fixture service asserts which worker it ends up driving.
