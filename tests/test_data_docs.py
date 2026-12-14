"""Checks that the data documentation matches the official SBA sources.

The lists below were copied from the official SBA data dictionary
(7a_504_foia_data_dictionary.xlsx, sheet "7(a) Data Dictionary") on 2026-12-14.
These tests check the documentation text only. They do not read any SBA data.
"""

from pathlib import Path

from sme_credit.config import load_config

ROOT = load_config().paths.root
DICTIONARY = (ROOT / "docs" / "data_dictionary.md").read_text(encoding="utf-8")
REGISTER = (ROOT / "data" / "raw" / "README.md").read_text(encoding="utf-8")

# Exact field names from the official 7(a) sheet, in the order given there.
OFFICIAL_7A_FIELDS = [
    "AsOfDate", "Program", "LocationID", "BorrName", "BorrStreet", "BorrCity",
    "BorrState", "BorrZip", "BankName", "BankFDICNumber", "BankNCUANumber",
    "BankStreet", "BankCity", "BankState", "BankZip", "GrossApproval",
    "SBAGuaranteedApproval", "ApprovalDate", "ApprovalFY", "FirstDisbursementDate",
    "ProcessingMethod", "InitialInterestRate", "FixedorVariableInterestInd",
    "TermInMonths", "NaicsCode", "NaicsDescription", "FranchiseCode", "FranchiseName",
    "ProjectCounty", "ProjectState", "SBADistrictOffice", "CongressionalDistrict",
    "BusinessType", "BusinessAge", "LoanStatus", "PaidInFullDate", "ChargeOffDate",
    "GrossChargeOffAmount", "RevolverStatus", "JobsSupported", "CollateralInd",
    "SoldSecMrktInd",
]  # fmt: skip

OFFICIAL_7A_STATUS_CODES = ["CANCLD", "CHGOFF", "COMMIT", "EXEMPT", "PIF"]

OFFICIAL_URLS = [
    "https://data.sba.gov/dataset/7a-504-foia",
    "https://data.sba.gov/sites/default/files/uploaded_resources/7a_504_foia_data_dictionary.xlsx",
]

SEVEN_A_CSV_FILES = [
    "FOIA_7a_FY1991_FY1999_asof_260930.csv",
    "FOIA_7a_FY2000_FY2009_asof_260930.csv",
    "FOIA_7a_FY2010_FY2019_asof_260930.csv",
    "FOIA_7a_FY2020_Present_asof_260930.csv",
]


def test_dictionary_documents_every_official_7a_field():
    missing = [f for f in OFFICIAL_7A_FIELDS if f not in DICTIONARY]
    assert missing == [], f"fields missing from docs/data_dictionary.md: {missing}"


def test_dictionary_documents_every_7a_status_code():
    missing = [c for c in OFFICIAL_7A_STATUS_CODES if c not in DICTIONARY]
    assert missing == [], f"status codes missing: {missing}"


def test_dictionary_states_absent_fields_explicitly():
    # These were in the planning skeleton but are not in the official dictionary.
    assert "ABSENT FROM OFFICIAL DICTIONARY" in DICTIONARY
    for concept in ("Loan identifier", "Borrower identifier", "Recovery amount"):
        assert concept in DICTIONARY, f"absent concept not recorded: {concept}"


def test_register_cites_dataset_page_and_dictionary_urls():
    for url in OFFICIAL_URLS:
        assert url in REGISTER, f"source URL not cited in data/raw/README.md: {url}"


def test_register_lists_all_four_7a_csv_files():
    for name in SEVEN_A_CSV_FILES:
        assert name in REGISTER, f"CSV file not listed in data/raw/README.md: {name}"


def test_register_records_the_licence_field():
    assert "U.S. Government Works" in REGISTER


def test_register_checksums_match_download_manifest():
    # Once the files are downloaded, the README must record the exact SHA-256
    # values from the manifest written by the download step. Skipped if absent.
    import json

    import pytest

    manifest = ROOT / "data" / "raw" / "download_manifest.json"
    if not manifest.exists():
        pytest.skip("no download manifest: raw data not downloaded in this checkout")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["entries"]
    assert len(entries) == 4
    for e in entries:
        assert e["sha256"] in REGISTER, f"checksum missing from README: {e['name']}"
        assert e["name"] in REGISTER


# Header line of FOIA_7a_FY1991_FY1999_asof_260930.csv, copied literally from bytes
# 0-16383 of the file on 2026-12-14. The other three 7(a) files have a
# byte-identical header line (same md5).
OBSERVED_CSV_HEADER = (
    '"AsOfDate","Program","LocationID","BorrName","BorrStreet","BorrCity",'
    '"BorrState","BorrZip","BankName","BankFDICNumber","BankNCUANumber",'
    '"BankStreet","BankCity","BankState","BankZip","GrossApproval",'
    '"SBAGuaranteedApproval","ApprovalDate","ApprovalFY","FirstDisbursementDate",'
    '"ProcessingMethod","InitialInterestRate","FixedorVariableInterestInd",'
    '"TermInMonths","NaicsCode","NaicsDescription","FranchiseCode","FranchiseName",'
    '"ProjectCounty","ProjectState","SBADistrictOffice","CongressionalDistrict",'
    '"BusinessType","BusinessAge","LoanStatus","PaidInFullDate","ChargeOffDate",'
    '"GrossChargeOffAmount","RevolverStatus","JobsSupported","CollateralInd",'
    '"SoldSecMrktInd"'
)


def test_observed_csv_header_matches_official_list_in_order():
    observed = [c.strip('"') for c in OBSERVED_CSV_HEADER.split(",")]
    assert len(observed) == 42
    assert observed == OFFICIAL_7A_FIELDS


def test_no_loan_number_column_in_observed_header():
    observed = [c.strip('"') for c in OBSERVED_CSV_HEADER.split(",")]
    assert "LoanNr_ChkDgt" not in observed
    assert [c for c in observed if "loan" in c.lower()] == ["LoanStatus"]


def test_observed_conflicts_are_recorded():
    # Each conflict between the official dictionary and the CSV must stay on record.
    assert "`P I F`" in DICTIONARY
    assert "CONFLICT" in DICTIONARY
    assert "`RevolverStatus`" in DICTIONARY and "`N` (236)" in DICTIONARY
    assert "`ProcessingMethod`" in DICTIONARY and "codes" in DICTIONARY


def test_register_records_total_size_of_7a_files():
    assert "909,017,482" in REGISTER


def test_docs_do_not_claim_ifrs9_compliance():
    # CLAUDE.md forbids claiming IFRS 9 compliance. Guards the new documents.
    for path in (
        ROOT / "docs" / "data_dictionary.md",
        ROOT / "data" / "raw" / "README.md",
    ):
        text = Path(path).read_text(encoding="utf-8")
        assert "IFRS 9 compliant" not in text
