"""Workbook writer: slot search, ghost-row protection, unidentifiable-result
skipping, appending with formulas, column migration, and value fidelity.
These tests guard the data-loss class of defects, in which an incorrect slot
assignment silently overwrites an existing invoice."""

from datetime import datetime

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.table import Table, TableColumn

from billocr.schemas.response_types import InvoiceResponse, Item
from billocr.xlsx import (
    BASKET_FORMULA,
    DATE_FORMAT,
    ID_FORMULA,
    ITEMS_COUNT_FORMULA,
    append_invoices,
    create_template,
    parse_date,
)

INVOICE_HEADERS = ["Invoice ID", "Date", "Issuer", "Basket Total", "Items Total"]
ITEM_HEADERS_FULL = ["Invoice ID", "Brand", "Name", "Quantity", "Unit Price", "Total", "Code"]


def _add_table(ws, display_name, headers, ref):
    table = Table(displayName=display_name, ref=ref)
    table.tableColumns = [TableColumn(id=i + 1, name=h) for i, h in enumerate(headers)]
    ws.add_table(table)


def build_workbook(path, invoice_rows=(), items_referenced=(), item_headers=None):
    """Synthetic target workbook mirroring the template the writer expects.

    invoice_rows: (date, issuer) pairs (or None) for data rows starting at 2.
    items_referenced: INV-ids with existing Items rows (ghost protection).
    item_headers: Items-sheet column headers (default: the full set).
    """
    wb = Workbook()
    inv = wb.active
    inv.title = "Invoices"
    for col, header in enumerate(INVOICE_HEADERS, 1):
        inv.cell(row=1, column=col).value = header
    for r, row in enumerate(invoice_rows, start=2):
        inv.cell(row=r, column=1).value = ID_FORMULA
        if row is not None:  # None = a pre-created but unused slot row
            date, issuer = row
            inv.cell(row=r, column=2).value = date
            inv.cell(row=r, column=3).value = issuer
        inv.cell(row=r, column=4).value = BASKET_FORMULA
        inv.cell(row=r, column=5).value = ITEMS_COUNT_FORMULA
    _add_table(inv, "tblInvoices", INVOICE_HEADERS, f"A1:E{max(len(invoice_rows) + 1, 2)}")

    items = wb.create_sheet("Items")
    headers = ITEM_HEADERS_FULL if item_headers is None else item_headers
    for col, header in enumerate(headers, 1):
        items.cell(row=1, column=col).value = header
    for r, inv_id in enumerate(sorted(items_referenced), start=2):
        items.cell(row=r, column=1).value = inv_id
    _add_table(items, "tblItems", headers, f"A1:G{max(len(items_referenced) + 1, 2)}")
    wb.save(path)
    return path


def make_resp(**kw):
    fields = {"name": None, "date": None, "issuer": None, "items": [], "total": None}
    fields.update(kw)
    return InvoiceResponse(**fields)


# --- parse_date -------------------------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [
        ("12/11/2026", datetime(2026, 11, 12)),          # day-first bills
        ("2026-11-12", datetime(2026, 11, 12)),          # ISO
        ("12/11/2026 06:06:13AM", datetime(2026, 11, 12)),  # time suffix stripped
        ("12.11.2026", datetime(2026, 11, 12)),
        ("not a date", None),
        (None, None),
        ("", None),
    ],
)
def test_parse_date(value, expected):
    assert parse_date(value) == expected


# --- slot search and ghost protection -------------------------------------------------

def test_writes_into_first_free_slot(tmp_path):
    target = build_workbook(
        tmp_path / "t.xlsx", invoice_rows=[(datetime(2026, 1, 1), "Used"), None]
    )
    ids = append_invoices(target, [make_resp(date="12/11/2026", issuer="Fresh Store")])
    assert ids == ["INV-002"]
    wb = load_workbook(target)
    inv = wb["Invoices"]
    assert inv.cell(row=3, column=2).value == datetime(2026, 11, 12)
    assert inv.cell(row=3, column=3).value == "Fresh Store"
    assert inv.cell(row=3, column=2).number_format == DATE_FORMAT
    assert inv.cell(row=3, column=4).value == BASKET_FORMULA  # formula cell untouched


def test_ghost_row_with_items_is_not_reused(tmp_path):
    # Row 2 appears empty (all-None headers) but Items already references
    # INV-001: reusing it would silently overwrite the earlier invoice's data.
    target = build_workbook(
        tmp_path / "t.xlsx", invoice_rows=[None, None], items_referenced={"INV-001"}
    )
    ids = append_invoices(target, [make_resp(date="12/11/2026", issuer="Next")])
    assert ids == ["INV-002"]  # row 3, not the referenced row 2


def test_unidentifiable_result_skipped(tmp_path):
    target = build_workbook(tmp_path / "t.xlsx", invoice_rows=[(datetime(2026, 1, 1), "Used")])
    assert append_invoices(target, [make_resp()]) == []
    wb = load_workbook(target)
    assert wb["Invoices"].max_row == 2  # nothing appended


def test_appends_new_row_when_no_slot_left(tmp_path):
    used = [(datetime(2026, 1, 1), "A"), (datetime(2026, 2, 2), "B")]
    target = build_workbook(
        tmp_path / "t.xlsx", invoice_rows=used, items_referenced={"INV-001", "INV-002"}
    )
    ids = append_invoices(target, [make_resp(date="12/11/2026", issuer="C")])
    assert ids == ["INV-003"]
    wb = load_workbook(target)
    inv = wb["Invoices"]
    assert inv.cell(row=4, column=1).value == ID_FORMULA
    assert inv.cell(row=4, column=4).value == BASKET_FORMULA
    assert inv.cell(row=4, column=5).value == ITEMS_COUNT_FORMULA
    assert inv.tables["tblInvoices"].ref == "A1:E4"


def test_multiple_responses_sequential_ids(tmp_path):
    target = build_workbook(tmp_path / "t.xlsx")  # zero pre-filled rows
    ids = append_invoices(
        target,
        [
            make_resp(date="12/11/2026", issuer="One"),
            make_resp(date="13/11/2026", issuer="Two"),
        ],
    )
    assert ids == ["INV-001", "INV-002"]
    wb = load_workbook(target)
    assert wb["Invoices"].cell(row=2, column=3).value == "One"
    assert wb["Invoices"].cell(row=3, column=3).value == "Two"


# --- items writing and migration ---------------------------------------------------------

def test_items_written_with_all_values(tmp_path):
    target = build_workbook(tmp_path / "t.xlsx")
    resp = make_resp(
        date="12/11/2026",
        issuer="Store",
        items=[Item(brand="Nadec", name="لبن", quantity=2, unit_price=6.25,
                    total_price=12.5, code="6281009501492")],
    )
    append_invoices(target, [resp])
    items = load_workbook(target)["Items"]
    row = [items.cell(row=2, column=c).value for c in range(1, 8)]
    assert row == ["INV-001", "Nadec", "لبن", 2, 6.25, 12.5, "6281009501492"]
    assert items.tables["tblItems"].ref.endswith("G2")


def test_missing_item_column_migrated_in(tmp_path):
    # Typical schema drift: an older workbook lacking the trailing Code column
    partial = ITEM_HEADERS_FULL[:-1]
    target = build_workbook(tmp_path / "t.xlsx", item_headers=partial)
    append_invoices(
        target,
        [make_resp(date="12/11/2026", issuer="S", items=[Item(name="x", **{"code": "abc"})])],
    )
    items = load_workbook(target)["Items"]
    headers = [items.cell(row=1, column=c).value for c in range(1, 8)]
    assert headers == ITEM_HEADERS_FULL
    names = [c.name for c in items.tables["tblItems"].tableColumns]
    assert "Code" in names
    assert items.tables["tblItems"].ref.startswith("A1:G")


def test_create_template_round_trip(tmp_path):
    """The shipped template generator feeds append_invoices end to end."""
    target = tmp_path / "target.xlsx"
    create_template(target, slots=5)
    resp = make_resp(
        date="12/11/2026",
        issuer="Store",
        items=[Item(brand="Nadec", name="لبن", quantity=2, unit_price=6.25, total_price=12.5)],
        total=12.5,
    )
    assert append_invoices(target, [resp]) == ["INV-001"]
    wb = load_workbook(target)
    inv = wb["Invoices"]
    assert inv.cell(row=2, column=2).value == datetime(2026, 11, 12)
    assert inv.cell(row=2, column=3).value == "Store"
    items = wb["Items"]
    row = [items.cell(row=2, column=c).value for c in range(1, 8)]
    assert row == ["INV-001", "Nadec", "لبن", 2, 6.25, 12.5, None]
    # the next response takes the following free slot; overwriting is refused
    other = make_resp(date="13/11/2026", issuer="Other")
    assert append_invoices(target, [other]) == ["INV-002"]
    with pytest.raises(FileExistsError):
        create_template(target)