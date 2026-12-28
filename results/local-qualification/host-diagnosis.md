# Model corruption on the RTX 5080

2026-12-27 PST. The incident boot reported 6400 MT/s on a Ryzen 7 9850X3D, 14%
above [AMD's 5600 MT/s limit for two single-rank modules](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9850x3d.html).
This is a concrete stability risk. The failed component remains unknown.
Keep [both compromised orders excluded](../binary-screen/result.md#input-integrity-incident)
and use the verified replacements only for screening.

## December 28 restart

At 14:22 Pacific, Philip authorized resuming local screens after changing
the BIOS settings. He deferred offline testing unless problems recur.
Both DIMMs now report 6000 MT/s. We have no independent readback of
the new Curve Optimizer or boost settings. The earlier configuration
used EXPO I, forced UCLK equal to MEMCLK, 2000 MHz FCLK, PBO Enhancement,
a positive boost override and all-core Curve Optimizer.

Both earlier resets were manual after lost remote access. The cause
remains open. Use fresh controls after the reboot and stop if an outage
or unexplained hash mismatch recurs. This lifts the screening hold only.
Production QAT remains on hold.

## December 28 interruption

Philip observed loss of remote access and rebooted manually. Local screen
and keyboard behavior are unknown. The last persisted response was at
02:36:51 PST. The next boot began at 02:46:49.
The interruption time and the faulting component are unknown. The reset
reason (ACPI power state transition) does not explain the earlier crash.

- The localhost benchmark stopped saving results and the scheduled
  02:40 system activity sample is absent. No link loss, network driver
  reset, Tailscale failure or suspend entry survived in the logs.
  Ethernet receive drops stayed near 0.62 per second through 02:30,
  with zero reported receive or transmit errors. A host or storage stall
  fits both missing local records better than lost connectivity alone.
  On recurrence, compare the physical console, a direct LAN connection
  and Tailscale before resetting if feasible.
- Job 953 was serving NVFP4 with the released W1_M drafter, eight slots,
  depth three. The experimental GPU top-1 switch was **off**. The CPU
  isolation audit was also in progress. No training was running.
- At 02:30, the last system activity sample showed 23.0 GiB available
  and no blocked tasks. No contemporaneous out-of-memory kill, GPU Xid,
  machine check, PCIe or NVMe fault survived. The previous journal ends
  at 02:33:42. Kdump was loaded but no dump or pstore record survived.
  There is no reliable temperature or power sample at the interruption.
- Apport identified the 02:06:47 segfault as a Python test server in
  the five-arm pytest fixture. The actual benchmark started at 02:20.
  Investigate the fixture separately. The SSD recorded one additional
  unsafe shutdown and one power cycle, with zero media or error-log entries.
- After reboot the original source, runtime and model pins verified.
  All 2,816 requests in 44 complete cells matched their reference, as
  did 320 more in five completed recovery cells. The last 48 responses
  in the unfinished cell matched the retry, including speculative counts.
  Exclude unfinished cells. Do not treat a split run as a completed
  controlled timing study. Job 954 was stopped during the investigation.
  No v2 architecture pilot ran.

The same two single-rank modules then reported 6400 MT/s. Prior transient
corruption makes stock memory testing the first diagnostic. The six
older GPU disconnects warrant a separate GPU and PCIe check. Neither
history identifies the cause of this incident.

## Second interruption

December 28, 2026 PST. The prior journal ends at 12:45:20 without a
shutdown trail. Local writes continued until at least 12:47:08, including
a B4 W1_M cache experiment and a CPU recipe rehearsal. The last saved
system activity sample at 12:40 showed 21.4 GiB available. The 12:50
sample is absent. The next boot began at 13:23:51. The reset reason
reports an ACPI power transition. Philip confirmed another manual reboot
after loss of remote access. The cause and failure time remain unknown. The kernel journal
has no warnings after 12:25 in the prior boot. Both DIMMs still reported
6400 MT/s configured. The GPU queue was paused for investigation.

Exclude interrupted job 979 from comparisons. Earlier job 978 completed.
Replaying its nine control cells on CPU reproduced 144 target signatures
and per-request draft counts. The B8 WSP 65K profile recorded 141 draft
calls for 817 sequences, a maximum of four positions per draft microbatch
and no batched feature handoff. Packing was disabled. Its pilot never ran.

Private evidence lives in `artifacts/foundation-1228/lead/incident-1247/`,
`lead/audit_packing.py` and `lead/audit_packing.log` under the same
foundation directory. Preserve the original `artifacts/batch-1228/` runs.

## What the damaged bytes did

Direct reads of the archived affected blocks reproduced all 597 recorded
differences. The two models had different tensors, formats and disk extents.
Both showed 64-byte lines at 0xc40 and 0xcc0 within each affected page.
All 288 upper halfwords changed, with 255 distinct XOR masks in the 256
drafter words alone. This rules out a single stuck bit or fixed XOR mask.
The offset pattern points to a common mechanism. File offsets do not
identify a DIMM, channel or physical address.

- **Target.** The 86 bytes in row 3400 of `blk.0.ffn_up.weight` changed
  318 dequantized Q4_K values. One 256-value block had damaged scales.
  Its L2 norm rose from 0.148 to 12.45 and every weight became positive.
  Across 72 identical requests the failing target emitted only 87 distinct
  token IDs versus 1,774 in the verified run. All 72 signatures changed.
- **Drafter.** The 511 bytes in `blk.1.ffn_gate.w1a1_packed` flipped
  1,993 signs across 10 rows, 995 in one direction and 998 in the other.
  The accepted or proposed count changed on 38/72 requests versus the
  verified replay. All 72 greedy outputs still matched the clean target.
  Greedy parity alone would have missed this fault.

The target spec at 10:27:55 carried the original digest. The runner
rehashed inputs before launch. The target warm-up already diverged.
The very next server on the same input matched the verified 50-token
warm-up, before the bad cached copy was saved at 10:29:26. We cannot
assume the first server consumed exactly the later snapshot. Its damage
is a plausible explanation for the collapse. No bad model was served
again to test causality.

The retry spec at 10:30:02 **already contained the bad drafter digest**
`cc2be517`, over two minutes before its server started. The launcher
had pinned whatever it just read. The two discoveries could stem from
one episode. The [current launcher](../../experiments/broad_eval.py)
checks original receipts and the [comparison](../../bitdraft/eval/compare.py)
rechecks inputs at completion. Retain independent pins across all stages.

Across six panels the 51 surviving mappings for these files were read-only
shared and none still covered the damaged lines. The loader uses read-only
mmap, copies offloaded weights toward the device and releases unused ranges.
A normal store through these mappings is unlikely. The snapshots miss load
time and other processes. There is no historical write trace. Persistent
file modification is also unlikely given unchanged metadata, matching
direct reads and recovery after the original targeted evictions. A bad
cache fill, later RAM corruption, kernel or driver write, or DMA fault
could all produce disagreement between cached and direct reads.

## Machine evidence

- Both 16 GB Corsair CMK32GX5M2B6400Z36 modules reported rank 1 and
  6400 configured. Repeated SPD reads agreed, including base CRCs.
  [Corsair lists 6400 at 1.35 V for the tested profile and 4800 at 1.1 V for SPD](https://www.corsair.com/us/en/p/memory/cmk32gx5m2b6400z36/vengeance-32gb-2x16gb-ddr5-dram-6400mt-s-cl36-memory-kit-cmk32gx5m2b6400z36).
  SMBIOS reports no system ECC. No EDAC controller is exposed. Actual
  voltages, selected profile and CPU tuning require firmware inspection.
  [ASUS lists newer stability updates](https://rog.asus.com/nz/motherboards/rog-strix/rog-strix-x870e-e-gaming-wifi/helpdesk_bios/)
  after BIOS 2402. No specific fix established. Keep firmware fixed for the comparison.
- The 21 available kernel journals since Nov 15 show six [GPU disconnects
  (Xid 79)](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)
  from Nov 25 through Dec 14 across two NVIDIA driver versions. None on
  the incident boot. No kernel entries at all from 10:20 through 10:42.
  GPU and NVMe are in separate translated IOMMU groups. No matching machine
  check, PCIe bus error, NVMe I/O error or IOMMU fault surfaced. Older
  I/O errors named nbd15. Both pstore directories were empty.
- The Samsung 9100 PRO still reports zero media errors and error-log
  entries. Unsafe shutdowns rose from 94 to 96 and power cycles from 117
  to 119 across the two manual resets. Check GPU power and PCIe history separately,
  especially if another disconnect occurs. [Clean short reads under
  training load](result.md#host-integrity) do not clear intermittent faults.

## Offline test for Philip

December 28, 13:41 Pacific. Philip reported Curve Optimizer tuning and
possible manual FCLK. A 60-second Linux stressapptest on 8 GiB at 6400
reported no errors. The check covered only a subset of RAM. Philip
authorized imaging the newly inserted 57.6 GiB Lexar USB only. Direct
readback matched all 258 MiB and the signed EFI executable. No firmware
or boot settings changed. The first two preparation steps are complete.
Offline testing was subsequently deferred. Private receipts are in
`artifacts/foundation-1228/lead/live-host/` (`ram-6400.log`,
`smart.log`, `usb-direct.log`).
The full procedure and read-back check are in `artifacts/host-diagnosis-1227/README.md`.

1. Finish jobs, back up, record current tuning and have recovery keys available.
   In that directory run `sha256sum -c MEDIA.sha256`. The [PassMark Free
   V12](https://www.memtest86.com/download.htm) x64 EFI signature verified
   against this host's enrolled Microsoft UEFI CA 2023. Actual USB boot remains untested.
2. In Ubuntu Disks, identify a spare USB drive of at least 2 GB by serial and
   size. Restore `memtest86-usb.img` to that whole USB drive. **This erases
   the selected drive.** Leave the internal NVMe untouched. Restart with Del
   or F2, photograph settings and use the [ASUS F8 boot menu](https://dlcdnets.asus.com/pub/ASUS/mb/13MANUAL/E25062_ROG_X870E_Series_BIOS_Manual_EM_WEB.pdf#page=7)
   to select the UEFI USB once. Leave Secure Boot enabled. Stop if rejected.
3. Run [four standard passes](https://www.memtest86.com/userguide/quick-start.html)
   over all available RAM per configuration. Save HTML reports and first
   error details. A current-settings run preserves the comparison. With
   Philip's approval prioritize stock CPU and Auto/JEDEC memory, EXPO/XMP
   off, expected 4800. Record actual speed. Treat errors, warnings, hangs
   or incomplete tests as unresolved. Allow several hours per configuration.
4. Failure with current tuning and success at stock implicates the
   combination. Retest EXPO alone before isolating FCLK and Curve
   Optimizer changes individually. Stay at the
   passing baseline. Failure at stock calls for separate module and slot
   tests. Errors following one stick implicate it. Errors following a
   slot implicate the board or controller path. Even after clean passes,
   require a pinned deterministic rehearsal at the intended settings.

## Recurrence capture

The opt-in local `guard.py` compares buffered, mapped and direct reads.
The first two share the page cache. Use a fresh label each time.

```bash
D=artifacts/host-diagnosis-1227
ionice -c 3 nice -n 15 .venv/bin/python -B "$D/guard.py" "spot_$(date +%s)" --frames
```

Both historical 1 MiB blocks matched live. Replays rejected both archived
faults and three agreeing bad views. First and repeated blocks matched,
and direct reads verified all nine first captures. The optional
[page-frame capture](https://docs.kernel.org/admin-guide/mm/pagemap.html)
used noninteractive sudo on failure and recovered frame numbers and flags
for all nine differing replay pages. These are present-day archive frames.
The original physical addresses are lost. Whole-file mode accepted the
correct ZIP pin and rejected an incorrect one. See the local README for
full scans and the NVFP4 pin. Spot checks cannot clear an entire file.

Stop on disagreement. Preserve all views and logs before any eviction.
Recurrence on the same physical frames across unrelated files favors the
memory path. A repeat at the same file offset on fresh frames and independent
direct reads shifts attention to storage. A repeat only during GPU loading
calls for a matched CPU-only control, tracing file writes and checking host
and device copies at upload. Keep diagnostics separate from timed runs.

## Artifact disposition

Philip owns `artifacts/host-diagnosis-1227/`. Keep it private through
resolution with the [prior evidence](result.md#artifact-disposition).
It contains model excerpts, frame numbers, incident analysis, output and
source checks, host receipts, guard, controls, verified USB image and
instructions. No earlier evidence retired.

December 28 evidence is private under `artifacts/overnight-1228/lead/`.
Keep `incident-0236/SHA256SUMS`, filtered logs, `crash-check.py`,
`crash-check.log`, original `fixed-run/`, `fixed-resume/` and both
interrupted directories. The latter tree links the 44 complete original
cells. Run the checksum check from the lead directory.
