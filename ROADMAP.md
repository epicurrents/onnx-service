# ONNX service roadmap

Open and deferred work, and the findings of the audit pass that are recorded rather than fixed.

## Closed by the audit pass

Recorded because each was reachable on the package's only path, and the list is the measure of how much of it had never been run.

- **No model could be loaded at all.** The service's `loadModel` sent the model path alone; the worker required a `dimensions` property with it and answered every load with a validation failure. The model's input shape and tensor names are now resolved from the model's own metadata when the caller states none.
- **A run reported success having run nothing.** The worker's loop checked a `continue` flag that only `resume` ever set, so a fresh run fell out of the loop on its first iteration and replied with an array of nulls and `success: true`.
- **The ONNX runtime could never load its WebAssembly.** The root path was passed to the runtime without a trailing slash, and the runtime both concatenates it onto the binary's file name and resolves the glue module against it as a URL — so one asked for a file that does not exist and the other asked in the directory above.
- **Pausing a run resolved it.** The worker posted the run's reply with whatever results it had when the pause took effect, so a caller awaiting the run was told it had finished.
- **Resuming a run destroyed it.** `resume` drove the loop with an empty sample array rather than the run's own samples, which fell straight through to the completion path and discarded the results.
- **Cancelling a run left its caller waiting for the life of the service.** The cancel was answered; the run it cancelled was not.
- **The worker answered no `shutdown`.** `GenericService.shutdown` awaits that commission before terminating anything, so the service could not be closed and its worker was never terminated.
- **Every result was the last result.** The result array was filled with one shared object, so each sample's output overwrote the one before it.
- **A refused commission rejected out of the methods that promise a boolean.** `cancelRun`, `pauseRun`, `resumeRun` and `loadModel` all awaited a commission the worker can refuse, with nothing to catch the rejection.
- **Progress was discarded.** The service looked the message up as a commission, found none, and dropped it; nothing ever moved `runProgress`.
- **The lint script had never read a configuration.** There was no flat config, and the pinned ESLint 8 lints `.js` by default, so `eslint src` exited reporting that the pattern matched no files. The first run against the family rule set reported fourteen problems.
- **There were no tests**, and no `vitest` in the manifest to run them with.
- **Loading a model leaked the session it replaced.** The worker held one session in a single field and overwrote it, so every model change stranded a WebAssembly arena for the life of the worker; `shutdown` released only whichever was loaded last. The worker now holds its models in a map and releases a session whenever it stops being reachable — replaced, unloaded, unresolvable, or still held at shutdown.
- **A run could not say which model to use.** With one session in one field, `run` used whatever had been loaded most recently, so two models could not be held at once and comparing them meant rebuilding a session each way. A run now names its model, holds it for its duration, and is refused if it names none while several are loaded.
- **The settled commissions were never released**, so the commission map grew by one entry per run for the life of the service.

## No consumer drives this package directly

Nothing registers it: there is no `registerService` call for it in the interface, no entry in the builder's `setup/workers/`, no profile naming the package, and no mention in the platform's own frontend. The builder's registry lists it and the external documentation names it in two package tables, which is the whole of its presence.

That is now partly by design — this package is the generic half, and what a deployment registers is a service from a package integrating a model. But it does mean every claim about how that package drives this one rests on the interface in [src/types.ts](src/types.ts) and on [tests/extensionPoints.test.ts](tests/extensionPoints.test.ts), rather than on use.

## The worker build emits a WebAssembly file nothing publishes

`npm run build:workers` writes a content-hashed copy of the ONNX runtime's WebAssembly — some 24 MB — into `umd/assets/`, and `files` publishes `umd/*.js` only. In the normal path that file is never fetched: the setup commission points the runtime at the host's own directory, and the runtime then asks for the unhashed name there.

The consequence is for the standalone bundle, which exists for a consumer whose content security policy forbids `blob:` workers. Served from the package as published, it has no WebAssembly to fall back on if the host serves none either, and the failure arrives as a 404 for a file whose name the consumer never chose. Either the emission should be suppressed or the requirement should be stated at the point of use; the requirement is in the README today.

## Smaller things

- **The pause duration is not cancelled.** `pauseRun(duration)` schedules a resume with `setTimeout` and keeps no handle, so a cancel during the pause is followed by the timer firing and attempting a resume. The resume is refused by the worker and reported, so nothing is corrupted, but the refusal is logged as a failure where it is really a stale timer.
- **`modelLoadedPromise` resolves true before any model has been loaded**, because the waiter map for `load` is created by the first `loadModel` call. `run` only consults it while the state is `loading`, so nothing reads it wrongly today.
- **`asymmetric-io-mutex` is declared and never imported.** It sits in both `devDependencies` and `peerDependencies`, and nothing in `src/` or `tests/` names it; the emitted declarations are free of it too. The one path that needs its types is core's `BaseWorker` declaration, which `OnnxWorker` extends — and core declares the package as a plain dependency, so a consumer gets it with core whether this package asks for it or not. Dropping both entries looks safe and was left alone only because the failure it could cause is a consumer's type resolution rather than anything this package's own checks would see.
- **The test doubles are duplicated in the package that extends this one.** [tests/onnxDouble.ts](tests/onnxDouble.ts) and [tests/loopback.ts](tests/loopback.ts) have near-identical copies downstream, because a library package has nowhere natural to publish test helpers from. A fix to one does not reach the other, and the copies have already begun to differ — the downstream one drives its own worker class. Either this package exports them from a `./testing` subpath, or the divergence is accepted and noted at the top of both.
- **Nothing exercises the worker entry module.** [src/onnx.worker.ts](src/onnx.worker.ts) installs an `onmessage` handler and delegates; the class behind it is covered, the file is not.
