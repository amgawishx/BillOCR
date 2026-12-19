"""InvoiceResponse -> target-workbook rows (sheets Invoices/Items, tables tblInvoices/tblItems).

Generic workbook pattern (the column layout below maps onto the target template):
- Invoices row: Date (datetime, mm-dd-yy) / Issuer written into the next
  empty slot row. Columns: A Invoice ID (formula), B Date, C Issuer,
  D Basket Total (SUMIF formula), E Items Total (COUNTIF formula); the
  formula cells are pre-formulated on every appended row and never written
  by the pipeline.
- Items rows: one plain-value row per Item (A Invoice ID, B Brand, C Name,
  D Quantity, E Unit Price, F Total, G Code), appended at the tail; the
  table ref follows. Headers/table columns missing from an older workbook
  are migrated in automatically.
- Omitted deliberately: `total` (Basket Total is a calculated SUMIF of
  Unit Price, not the document's grand total).

Slot search: the first row (top-down) with Date/Issuer both empty and no
items referencing its ID; a genuinely unused slot (never written, no items) is
reused, whereas a ghost row (written earlier with all-None headers but
carrying items) is not.
When no such slot exists a new row is appended carrying the formulas.

An unidentifiable result (Date/Issuer all None and zero items) is skipped
with a warning rather than written: an all-None invoice row appears empty, so
the next image's slot search would reuse it and silently overwrite the
previous invoice's data.
"""

import logging
import re
from datetime import datetime
from pathlib import Path

import openpyxl
from openpyxl.worksheet.table import Table, TableColumn

from billocr.schemas.response_types import InvoiceResponse

LOGGER = logging.getLogger(__name__)

ID_FORMULA = '="INV-"&TEXT(ROW()-1,"000")'
BASKET_FORMULA = "=SUMIF(tblItems[Invoice ID], tblInvoices[[#This Row],[Invoice ID]], tblItems[Unit Price])"
ITEMS_COUNT_FORMULA = (
    "=COUNTIF(tblItems[Invoice ID], tblInvoices[[#This Row],[Invoice ID]])"
)
DATE_FORMAT = "mm-dd-yy"

# Template column layout (see the module docstring):
INVOICE_LAST_COL = "E"  # A ID | B Date | C Issuer | D Basket | E Items-count
ITEM_HEADERS = ("Brand", "Name", "Quantity", "Unit Price", "Total", "Code")
ITEMS_LAST_COL = "G"  # A Invoice ID | B..G = ITEM_HEADERS

# shortcut: fixed day-first list; extend when a new bill date layout appears
_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d/%m/%y")
# bill dates print as "12/11/2026 06:06:13AM": the time component is
# removed before matching
_TIME_SUFFIX = re.compile(r"\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?[Mm]\.?)?$")


def parse_date(value: str | None) -> datetime | None:
    """Parses a bill date string into a datetime; unparseable input yields
    None (the column holds datetimes)."""
    if value is None:
        return None
    value = _TIME_SUFFIX.sub("", value.strip()).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None


def _widen_ref(ref: str, last_col: str) -> str:
    """Widens a table/autoFilter reference such as "A1:D42" so that it ends
    at ``last_col``."""
    first, last = ref.split(":")
    if last[0] < last_col:
        last = f"{last_col}{last[1:]}"
    return f"{first}:{last}"


def _ensure_item_columns(items) -> None:
    """Ensures the item headers (columns B..G), their table columns, and
    widened references.

    An older workbook missing any header receives it (together with its
    table column) in place; the table/autoFilter references are widened so
    that Excel does not present a content-repair prompt upon opening the
    workbook.
    """
    table = items.tables["tblItems"]
    for offset, header in enumerate(ITEM_HEADERS):
        col = 2 + offset
        if items.cell(row=1, column=col).value != header:
            items.cell(row=1, column=col).value = header
        if not any(c.name == header for c in table.tableColumns):
            table.tableColumns.append(
                TableColumn(id=len(table.tableColumns) + 1, name=header)
            )
    table.ref = _widen_ref(table.ref, ITEMS_LAST_COL)
    if table.autoFilter is not None:
        table.autoFilter.ref = _widen_ref(table.autoFilter.ref, ITEMS_LAST_COL)


def _referenced_ids(items) -> set[str]:
    """The set of Invoice IDs referenced by Items rows - a row whose ID
    appears here has data referencing it and must not be treated as a free
    slot."""
    return {
        str(items.cell(row=r, column=1).value)
        for r in range(2, items.max_row + 1)
        if items.cell(row=r, column=1).value is not None
    }


def invoice_to_rows(response: InvoiceResponse) -> tuple[tuple, list[tuple]]:
    """Converts the response to (date, issuer) and [(brand, name, quantity,
    unit_price, total_price, code), ...]."""
    invoices = (parse_date(response.date), response.issuer)
    items = [
        (
            item.brand,
            item.name,
            item.quantity,
            item.unit_price,
            item.total_price,
            item.code,
        )
        for item in response.items
    ]
    return invoices, items


def create_template(path: Path | str, slots: int = 100) -> Path:
    """Creates an empty target workbook carrying the pattern append_invoices
    expects: sheets Invoices/Items with tables tblInvoices/tblItems, and
    ``slots`` pre-formulated empty Invoice rows (ID/Basket Total/Items Total
    formulas). Refuses to overwrite an existing file.
    """
    if slots < 1:
        raise ValueError("slots must be >= 1")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"template already exists: {path}")

    wb = openpyxl.Workbook()
    invoices = wb.active
    assert invoices is not None  # a fresh Workbook always carries an active sheet
    invoices.title = "Invoices"
    headers = ("Invoice ID", "Date", "Issuer", "Basket Total", "Items Total")
    for col, header in enumerate(headers, 1):
        invoices.cell(row=1, column=col).value = header
    for row in range(2, slots + 2):
        invoices.cell(row=row, column=1).value = ID_FORMULA
        invoices.cell(row=row, column=4).value = BASKET_FORMULA
        invoices.cell(row=row, column=5).value = ITEMS_COUNT_FORMULA
    table = Table(displayName="tblInvoices", ref=f"A1:{INVOICE_LAST_COL}{slots + 1}")
    table.tableColumns = [
        TableColumn(id=i + 1, name=header) for i, header in enumerate(headers)
    ]
    invoices.add_table(table)

    items = wb.create_sheet("Items")
    item_headers = ("Invoice ID", *ITEM_HEADERS)
    for col, header in enumerate(item_headers, 1):
        items.cell(row=1, column=col).value = header
    item_table = Table(displayName="tblItems", ref=f"A1:{ITEMS_LAST_COL}2")
    item_table.tableColumns = [
        TableColumn(id=i + 1, name=header) for i, header in enumerate(item_headers)
    ]
    items.add_table(item_table)

    wb.save(path)
    return path


def append_invoices(path: Path | str, responses: list[InvoiceResponse]) -> list[str]:
    """Adds the InvoiceResponses to the workbook following the existing
    pattern.

    Performs one load and one save per batch; an empty batch modifies
    nothing. Returns the assigned Invoice IDs in input order (Invoices row
    N -> INV-(N-1), zero-padded); unidentifiable results (all-None headers
    and no items) are skipped and yield no ID.
    """
    if not responses:
        return []

    wb = openpyxl.load_workbook(path)
    invoices, items = wb["Invoices"], wb["Items"]

    _ensure_item_columns(items)
    referenced = _referenced_ids(items)

    assigned: list[str] = []
    for response in responses:
        invoice_values, item_values = invoice_to_rows(response)

        # Unidentifiable: no Date/Issuer and no items. An all-None row
        # appears empty, so the slot search would reuse it and silently
        # overwrite the previous invoice's data. It is therefore skipped
        # (and logged) rather than written.
        if all(v is None for v in invoice_values) and not item_values:
            LOGGER.warning(
                "skipped invoice %r: no date/issuer and no items "
                "- unidentifiable, not written to workbook",
                response.name,
            )
            continue

        # Free slot: Date/Issuer both empty and no items referencing its ID
        # (a ghost row written earlier with all-None headers carries items).
        row = next(
            (
                r
                for r in range(2, invoices.max_row + 1)
                if all(invoices.cell(row=r, column=c).value is None for c in (2, 3))
                and f"INV-{r - 1:03d}" not in referenced
            ),
            invoices.max_row + 1,
        )
        if row > invoices.max_row:  # no empty slot remains: append, carrying the formulas
            invoices.cell(row=row, column=1).value = ID_FORMULA
            invoices.cell(row=row, column=4).value = BASKET_FORMULA
            invoices.cell(row=row, column=5).value = ITEMS_COUNT_FORMULA
            table = invoices.tables["tblInvoices"]
            table.ref = f"A1:{INVOICE_LAST_COL}{row}"
            if (
                table.autoFilter is not None
            ):  # tables without an autoFilter omit the second reference
                table.autoFilter.ref = f"A1:{INVOICE_LAST_COL}{row}"

        for col, value in zip((2, 3), invoice_values):
            cell = invoices.cell(row=row, column=col)
            cell.value = value
            if col == 2:
                cell.number_format = DATE_FORMAT

        invoice_id = f"INV-{row - 1:03d}"
        if item_values:
            first = items.max_row + 1
            for offset, values in enumerate(item_values):
                items.cell(row=first + offset, column=1).value = invoice_id
                for col, value in zip(range(2, 2 + len(values)), values):
                    items.cell(row=first + offset, column=col).value = value
            last = first + len(item_values) - 1
            table = items.tables["tblItems"]
            table.ref = f"A1:{ITEMS_LAST_COL}{last}"
            if table.autoFilter is not None:
                table.autoFilter.ref = f"A1:{ITEMS_LAST_COL}{last}"
            referenced.add(invoice_id)  # this row now has items; not a free slot

        assigned.append(invoice_id)

    wb.save(path)
    return assigned
