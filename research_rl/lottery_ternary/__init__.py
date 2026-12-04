"""Independent runner interfaces for the lottery-versus-ternary benchmark.

The CLI imports tracks lazily to set CPU thread limits before importing Torch.
Each runner returns a JSON-serializable dictionary containing its measurements,
audit evidence, and any track-level gates. Measured losses are ordinary results.

Run interfaces (the CLI passes supported keyword arguments):

* ``ticket_experiment.run_ticket(*, seeds, device, quick)``
* ``byte_matched_experiment.run_byte_matched(*, seeds, device, quick)``
* ``throughput.run_throughput(*, seeds, device, quick)``
* ``qwen_probe.run_qwen_probe(*, seeds, device, quick)``

Tracks with no random-seed dimension may instead accept a single ``seed``.
An offline probe may report ``status="skipped"`` with its concrete reason.
"""
