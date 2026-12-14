# Swift 6.4 Engineering & Agent Orchestration Contract

## 1. Mandatory Skill Routing (Progressive Disclosure)
Before proposing designs, writing code, running real-model benchmarks, or reviewing changes, you MUST load and follow the corresponding skill from `.claude/skills/` (mirrored at `.agents/skills/`):

| Task Intent | Trigger Condition | Required Skill Path |
|---|---|---|
| **Role & Entry Point** | Any task that reads, writes, reviews or debugs Swift here; unsure which skill applies | `.claude/skills/swiftcoder/SKILL.md` |
| **Architecture & Modularity** | Designing targets, `Package.swift` topology, DI boundaries, actor isolation domains, or choosing patterns | `.claude/skills/swift-64-architecture/SKILL.md` |
| **Coding & Optimization** | Writing features, optimizing memory/ARC, using `Span`/`UniqueBox`/`Ref`, or implementing async workflows | `.claude/skills/swift-64-optimization-coding/SKILL.md` |
| **PR Review & Security Audit** | Reviewing diffs, auditing concurrency/reentrancy, checking CoW allocations, or verifying complexity | `.claude/skills/swift-64-pr-review/SKILL.md` |
| **Lean Diff & YAGNI Discipline** | Choosing the smallest complete solution (`YAGNI -> reuse -> stdlib -> native`) and reviewing lean diffs | `.claude/skills/ponytail/SKILL.md`, `.claude/skills/ponytail-review/SKILL.md` |
| **Races & Cross-Thread Hazards** | Reviewing or writing code that runs the model from more than one thread or task, adds a lock/condition/`@unchecked Sendable`, or debugging a crash/hang/divergence that appears only under load | `.claude/skills/swift-race-review/SKILL.md` |
| **Concurrency in Depth** | `async`/`await`, actors, task groups, `AsyncStream`, continuations, cancellation, strict-concurrency diagnostics | `.claude/skills/swift-concurrency-pro/SKILL.md` |
| **Swift Testing in Depth** | Writing or reviewing tests: structure, `#expect`/`#require`, parameterized and async tests, confirmations, traits | `.claude/skills/swift-testing-pro/SKILL.md` |
| **Real-Model Benchmarks & Parity** | Running MLX weights on Metal (`PerformanceBenchmark`, PPL/passkey/memory, GPU lock, PR tables) | `.claude/skills/basalt-model-runs/SKILL.md` |
| **Inside a Running Model & basalt MCP** | Wrong answers, layer anatomy, tensor stats, prompt-cache tree, or calling `basalt serve --mcp` | `.claude/skills/model-xray/SKILL.md` |
| **Model Surgery & Weight Edits** | Targeted weight edits (`weights_delta`, rank-1 `adapter_apply`, `steer_commit`, `tensor_pack`, `MLXNN.Module` code/scale updates) | `.claude/skills/model-surgery/SKILL.md` |
| **API Facts & Xcode MCP** | Relying on a Swift 6.2–6.4 / stdlib / framework API from memory (`DocumentationSearch` via `mcp__xcode__*` or helper) | `.claude/skills/xcode-mcp/SKILL.md` |
| **Defect Journal & Anti-Recurrence** | Auditing defects, fixing regressions, reviewing specs or PRs, validating real models, or verifying test methods (`defect_journal.swift` via `jj`) | `.claude/skills/defect-journal/SKILL.md` |
| **Agent Coordination** | Messaging another coding agent on this Mac (claude, agy, glm, qwen), claiming or releasing the shared GPU, requesting or answering a review, waiting for the next event | `.claude/skills/agent-bus/SKILL.md` |

*Rule:* Never implement architectural changes or performance-critical paths from memory—always read the matching `SKILL.md` and `CONTRIBUTING.md` first. External runtime ops live in `docs/AGENT_OPERATIONS.md`.

---

## 2. Toolchain & Strict Language Baseline
- **Toolchain**: Swift 6.4 (`swift-tools-version: 6.4`, Xcode 27 / Swift Build engine, `.macOS(.v27)`).
- **Language Mode**: Strict Swift 6 concurrency mode (`swiftLanguageModes: [.v6]`).
- **Module Disambiguation (SE-0491)**: Resolve symbol collisions explicitly via module selectors (`ModuleName::SymbolName`).
- **Opaque Optional Types (SE-0521)**: Use `some Protocol?` instead of existential `any Protocol?` unless runtime heterogeneity is required.

---

## 3. Build & Test Execution Policy (`swift build` / `swift test`)

All code modifications must pass these deterministic CLI verification gates before task completion:

### Build Gates
1. **Debug Strict Gate (Zero Warnings)**:
   ```bash
   swift build -Xswiftc -warnings-as-errors
   ```
2. **Release Optimization & Specialization Check** (required when modifying generics, `@inlinable`, `~Copyable`, or hot paths):
   ```bash
   swift build -c release -Xswiftc -warnings-as-errors
   ```

### Test Gates (`Swift Testing` Framework Only)
1. **Standard Parallel Execution**:
   ```bash
   swift test --parallel
   ```
2. **Targeted Suite Execution** (use during iterative TDD before full run):
   ```bash
   swift test --parallel --filter <TargetTests.SuiteName>
   ```
3. **Thread Sanitizer (TSan) / Repetition Gate** (mandatory for any change touching `actor`, `AsyncSequence`, `Task`, `sending`, or shared state):
   ```bash
   swift test --parallel --sanitize=thread
   ```

---

## 4. Non-Negotiable Code & Test Constraints
- **Zero Code Comments (`CONTRIBUTING.md`)**: Do not add `//`, `///`, or `/* */` comments in Swift code; remove surrounding comments when modifying code. Verify with `swift scripts/check_no_new_comments.swift origin/main`.
- **Testing Standard**: Use the modern `Testing` module (`import Testing`, `@Suite`, `@Test`, `#expect`, `#require`). Never create new `XCTestCase` classes. No arbitrary `Task.sleep` in unit tests; use deterministic continuations or clock injection.
- **Kernel Admission Rule (#228)**: A custom kernel or new decode path lands only with (a) a parity test against the stock MLX graph on a tiny fixture from `TinyModel.make(_:)` (`Tests/BasaltTests/Fixtures/TinyModels.swift`): exact for token ids and expert indices, within a stated float tolerance for logits and weights; and (b) no mocked engine below `BasaltServer` (`MockInferenceEngine` is for REST/controller tests only). A new architecture gets a `TinyModel.Family` case, not a suite-local builder.
- **Universal Converter Parity (`CONTRIBUTING.md` "Quantization and universal converter", #546)**: Any new quantization format, basis/normalization transform, mixed-precision allocator, or post-quantization refinement method must register and wire full `any-to-any` support across `QuantizationTarget`, `UniversalSourceReader`, `UniversalModelConverter`, CLI `models convert`, REST `/v1/models/convert*`, and macOS `ConvertModelSheet` (with EN/RU `Localizable.strings`).
- **Memory & Ownership (Swift 6.4)**:
  - Prefer `InlineArray` and `Span` / `RawSpan` over heap arrays and unsafe pointers.
  - Prefer `UniqueBox` and `UniqueArray` (SE-0517/0527) for single-owner heap buffers to eliminate ARC and Copy-on-Write (CoW) overhead.
  - Use `borrow` / `mutate` accessors and `Ref` / `MutableRef` (SE-0519) for zero-copy views into noncopyable (`~Copyable`) or large value types.
  - Use `Iterable` (SE-0516) for borrowing iteration over noncopyable or large element sequences.
- **Concurrency & Lifecycle (Swift 6.4)**:
  - Use `defer { await cleanup() }` (SE-0493) for deterministic async resource teardown.
  - Wrap critical rollback/flush logic in `withTaskCancellationShield` (SE-0504).
  - Re-validate actor state after every `await` suspension point (actor reentrancy guard).
  - **Banned Primitives**:
    - `DispatchQueue`, `DispatchSemaphore`;
    - `NSLock`/`NSCondition`/`os_unfair_lock`;
    - `Task.detached`;
    - `ObservableObject` / `@Published`;
    - `@unchecked Sendable` and `nonisolated(unsafe)`.

    Each needs a written reason. The site list only shrinks (#300).
  - **Race-free by construction (#300)**:
    - state changes are synchronous reducers in the value core, with no `await` inside;
    - results applied after an `await` check an epoch or generation token;
    - shared state is released by `consuming` methods on its owning actor, never in a `deinit`;
    - MLX objects never leave their owner.

---

## 5. Pre-Completion Definition of Done (DoD)
1. Target architecture and module boundaries comply with `swift-64-architecture` and `ponytail`.
2. Zero warnings on `swift build -Xswiftc -warnings-as-errors` and zero new comments (`swift scripts/check_no_new_comments.swift origin/main`).
3. No new function over CCN 15 / 60 lines of code / 6 parameters, no new type body over 200 lines of code (legacy types aim for ≤ 450), no extension over 150, no file over 600 lines; nothing already over a limit grows (`swift scripts/check_size_limits.swift origin/main --impact`, CONTRIBUTING "Size and complexity"). Code follows the value core / actor shell split (CONTRIBUTING "Value core, actor shell").
4. All unit and parameterized `@Test` suites pass under `swift test --parallel`.
5. Self-review completed against `swift-64-pr-review` (5 Gates) and `ponytail-review`.
