"""Model backends behind dispatch.constructor(): four LLM slots (local_ocr,
ocr_items, names, agent) plus two non-LLM ANN image models, one module per
slot. Adding a slot means adding it to this list, to dispatch.PROVIDERS, and
to the README Extending guide.

Heavy third-party stacks (torch, transformers, openai, cv2, camoufox) are
imported inside the functions that require them - importing any backend
module remains lightweight, and each dependency group maps onto a pip extra
(README.md).
Slot configuration comes from BILL_OCR_* environment variables; the
defaults are placeholders.
"""