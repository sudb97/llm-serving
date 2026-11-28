# M1 notes

Still the laptop. No GPU, no bill. The [timeline](progress.html) is the status.

## What this block is

- **Harness.** The same stopwatch for every server. It records how long until the first piece of the reply, how long each later piece takes, and how many pieces per second.
- **Middle and slow end.** p50 is the middle time. p99 is the slow end. One average hides the slow replies.
- **Cost.** Dollars per million pieces only if a rental rate was actually paid. On the laptop that rate is empty, so the cost field stays empty. These files are not resume numbers.
- **Runbooks.** Written steps for the paid days. Nothing is rented here.
- **Triton.** A general model server from NVIDIA. Skipped here so a huge image is not downloaded.
- **Limits not chosen.** The pass/fail cutoffs, and how different two runs may be, are not locked. The scripts can run. They do not pretend a cutoff was agreed.
- **Roofline.** A later picture of how close a GPU came to its advertised speed. Until a real run exists, the notebook says not measured.

## Still open

Which autoscaler, which small model name, which exact compressed weight file, and whether the exam tool is installed here or only on the rented machine.
