# Linting and upstream merge discipline

Updated 2026-12-17.

The fork now includes work beyond core `/v1/responses`. We lint our changes to
catch mistakes. We also merge upstream regularly, so every unrelated cleanup
in an upstream file can cost us another conflict.

## Which rule applies?

**Across the fork, fix every diagnostic our changes introduce.** The purpose
of the change determines whether to clean up existing findings in a file.

- **Core `/v1/responses` work only.** Leave each intentionally modified file
  free of VS Code Problems under the normal project configuration. Fix existing
  editor diagnostics in those files too, keeping fixes local and preserving
  behavior. Keep fork-owned Responses code clean under standalone clang-tidy
  too. Upstream files may still have standalone clang-tidy findings.
- **Other fork work, including Qwen4 verification.** Fix diagnostics caused by
  our change, including any reported on unchanged lines. Leave pre-existing
  diagnostics alone. For example, changing the draft limit in
  `server-context.cpp` does not justify adding braces to unrelated upstream code.

When attribution is unclear, compare diagnostics before and after the change
using the same tools, configuration and compile commands. Compare the findings
themselves, since a new warning can replace an old one without changing the
count. Report any inherited findings separately.

## Upstream files

Preserve upstream's conventions, include ordering, formatting, and use of
transitive includes where practical. Keep edits to the minimum needed for
correct behavior and the applicable lint rule. Avoid whole-file formatting,
automatic include cleanup and unrelated changes to upstream headers.

Real correctness defects still deserve attention regardless of when a
diagnostic first appeared.

## Code we own

Use the repository's `.clang-tidy` for C++ code we own across the fork.
Prefer explicit dependencies and keep new files clean. For existing files,
apply the scope above. Run standalone clang-tidy with
`build/compile_commands.json` and restrict header diagnostics to headers we
own or intentionally changed.

A suppression needs a concrete reason that the diagnostic is inapplicable and
an adjacent comment explaining that reason. Do not suppress real defects or
weaken shared configuration just to obtain a clean result.

## Problems and clang-tidy are different checks

VS Code's Problems view shows diagnostics published by its configured tools.
In our current setup, C++ diagnostics come from clangd. It runs supported
clang-tidy checks, but its diagnostics are not identical to running the
standalone `clang-tidy` executable with the repository configuration.

For example, `.clang-tidy` enables `misc-include-cleaner` through `misc-*`.
Clangd explicitly disables that tidy check and uses its own include analysis.
Its `Diagnostics.MissingIncludes` setting defaults to `None`. Enabling
`MissingIncludes: Strict` would expose additional missing-direct-include
Problems; it is not enabled in our current editor configuration.

In the Responses investigation, `server.cpp` still compiled after removing
`<cstdio>` because `common.h` includes it. Standalone clang-tidy warned about
`fprintf`, while the editor showed no additional Problem. The existing three
Problems concerned braces, a method that could be `const`, and an unnamed
parameter. Those editor diagnostics were the cleanup target.

Do not infer that an editor is clean from a successful build, or that a touched
upstream file must be standalone-tidy clean because its editor is clean. Check
the actual tool and configuration used, and state what was verified. Changing
diagnostic settings is a separate policy decision, not part of making a file
appear clean.

References: [clangd configuration](https://clangd.llvm.org/config.html#diagnostics),
[clangd's exclusion of the tidy include-cleaner check](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/clang-tools-extra/clangd/TidyProvider.cpp#L205-L206).
