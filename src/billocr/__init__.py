"""BillOCR: multi-reading bill/invoice/receipt extraction to structured records.

Two independent OCR readings, two processing branches, and one compare/merge
turn per document ensure that no single garbled reading invalidates an
invoice record. The heavy model stacks (torch, transformers, browsers) load
lazily behind dependency extras - see README.md; importing this package
remains lightweight.
"""

from billocr.schemas.response_types import Item, InvoiceResponse

__version__ = "0.1.0"

__all__ = ["Item", "InvoiceResponse", "__version__"]