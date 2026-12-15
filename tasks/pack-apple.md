# Interrupted coding Speed Pack comparison

## Goal

Compare the 1,000-prompt llama.cpp Speed Pack with its domain-trained 4-bit control.

## Authorized

On 2026-12-14 Philip resumed basic pack work and authorized MacBook Pro, CPU and Neural
Engine exploration. Limit to the matched 16k control, no extra domains or shared host changes.

## Done when

Verify the matched 4-bit export over 64 coding prompts at each of five depths. Record
evidence, retire the shared feature cache under the preflight and close the task.

## State

2026-12-15 Philip paused the 5080 and authorized continued Mac work.
The requested reboot and CUDA check passed. Leave the GPU paused pending
Philip's go. The [Mac serving screen](../results/metal-serving/result.md)
finished with an experimental backend and an unresolved greedy output change.

No live job or GPU marker. The [screen](../results/pack-screen/result.md) and
[Apple and CPU work](../results/apple-projections/result.md) are recorded.
Codex on main e42e2d0b, boot 6d03feaf-6af0-4a2f-b11d-e02873bce761. Paths below
relative to artifacts/phase1-speed-packs. Task 634 refused disk admission before training.
Task 635, jobwatch bitdraft:coding-control, PID 43595 start tick 516344 at 23:04:01 PST,
attempt da440faa4efd4a10969ec1fc1546968c, marker active-coding, ran
scripts/finish-coding.sh with scripts/coding_control.py. At 23:07:59 NVIDIA Xid 79
and 154 reported GPU loss and node reboot required. Controller stopped after 235.69 s,
1,365/4,000 updates, only update zero saved. No 4-bit coding export exists.
The runner used a 5,242,880,000-byte state bound (same-shape ReAct final state
5,096,586,403), two states, one export and unchanged 1 GiB reserve. The regenerable
c0/c1 cache temporarily used tmpfs. Both directories are back on disk and verified against
coding-cache.sha256. No volatile copies remain. Preserve runs/llamacpp-1000-4bit,
data/llamacpp-1000, writer and control inputs for recovery.

## Next

After Philip resumes 5080 work, verify GPU health, allocation, lease and disk
headroom (at least 22,129,147,904 bytes for this fresh intent). Check preflight.md,
the failed Store and source identity. Use a fresh run directory for a restart from zero,
preserve failed records, and update the evaluation path. Queue via jobwatch, expect
about 8 updates/s, export within 16 min and at most 5 min per depth. Stop on failure
or any exactness miss. Do not repeat the completed one-bit sweep.
