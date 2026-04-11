"""
Invoice Data Extraction — OpenEnv Environment

A real-world simulation where an AI agent extracts structured data from
raw invoice text (simulating OCR output). The agent must identify vendor
details, amounts, dates, line items, and more.

Corpus: 15 invoices — 9 Indian (GST, various formats), 6 international.

Tasks:
  1. basic_extraction   (easy)   – vendor, invoice number, date, total
  2. detailed_extraction (medium) – + currency, tax, line items
  3. full_extraction     (hard)   – + payment terms, due date, subtotal, discount, verification
"""

from __future__ import annotations

import random
import re
from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# Typed Models

class LineItem(BaseModel):
    description: str = ""
    quantity: float = 0.0
    unit_price: float = 0.0
    amount: float = 0.0


class InvoiceGroundTruth(BaseModel):
    vendor_name: str
    invoice_number: str
    date: str
    total_amount: float
    currency: str = "INR"
    tax_amount: float = 0.0
    subtotal: float = 0.0
    discount: float = 0.0
    due_date: str = ""
    payment_terms: str = ""
    line_items: List[LineItem] = Field(default_factory=list)


class Invoice(BaseModel):
    id: str
    raw_text: str
    ground_truth: InvoiceGroundTruth
    difficulty: str = "easy"


class Observation(BaseModel):
    current_invoice: Optional[Dict[str, str]] = None
    invoices_remaining: int = 0
    invoices_processed: int = 0
    current_score: float = 0.0
    task_name: str = ""
    done: bool = False
    last_action_error: Optional[str] = None


class Action(BaseModel):
    vendor_name: str = ""
    invoice_number: str = ""
    date: str = ""
    total_amount: Optional[float] = None
    currency: str = ""
    tax_amount: Optional[float] = None
    subtotal: Optional[float] = None
    discount: Optional[float] = None
    due_date: str = ""
    payment_terms: str = ""
    line_items: List[Dict[str, Any]] = Field(default_factory=list)


class RewardBreakdown(BaseModel):
    field_scores: Dict[str, float] = Field(default_factory=dict)
    line_items_score: float = 0.0
    penalty: float = 0.0
    total: float = 0.0


# Invoice Corpus — 15 invoices (9 India, 6 international)

INVOICE_CORPUS: List[Invoice] = [

    # ── INDIA EASY (4) ───────────────────────────────────────────────────────

    Invoice(
        id="IND-001",
        difficulty="easy",
        raw_text="""
TAX INVOICE

Rajesh Electronics Pvt. Ltd.
GSTIN: 29AABCR1234F1Z5
#42, MG Road, Bengaluru, Karnataka 560001

Invoice No: RE/2024-25/0156
Date: 15-Mar-2024

Bill To: Infosys BPO Ltd., Electronic City, Bengaluru

S.No   Description                   Qty    Rate (Rs.)     Amount (Rs.)
----------------------------------------------------------------------
1      Dell Monitor 27" 4K            10     32,500.00    3,25,000.00
2      Logitech Wireless Keyboard     25      1,800.00       45,000.00
3      USB-C Docking Station          10      4,200.00       42,000.00

                                          Subtotal:     4,12,000.00
                                          CGST (9%):       37,080.00
                                          SGST (9%):       37,080.00
                                          Total Tax:       74,160.00
                                          Grand Total: Rs.4,86,160.00

Payment Terms: Net 30
Due Date: 14-Apr-2024
Bank: HDFC Bank, MG Road Branch
A/C: 50200012345678 | IFSC: HDFC0001234
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Rajesh Electronics Pvt. Ltd.",
            invoice_number="RE/2024-25/0156",
            date="2024-03-15",
            total_amount=486160.00,
            currency="INR",
            tax_amount=74160.00,
            subtotal=412000.00,
            discount=0.0,
            due_date="2024-04-14",
            payment_terms="Net 30",
            line_items=[
                LineItem(description='Dell Monitor 27" 4K', quantity=10, unit_price=32500.00, amount=325000.00),
                LineItem(description="Logitech Wireless Keyboard", quantity=25, unit_price=1800.00, amount=45000.00),
                LineItem(description="USB-C Docking Station", quantity=10, unit_price=4200.00, amount=42000.00),
            ],
        ),
    ),

    Invoice(
        id="IND-002",
        difficulty="easy",
        raw_text="""
Sharma & Sons Trading Co.
Shop No. 14, Sadar Bazaar, Delhi 110006
GSTIN: 07AABCS5678D1Z3

INVOICE

Invoice #: SST-2024-0089
Date: 22/01/2024

Customer: Delhi Public School, Vasant Kunj

Description                     Qty      Rate       Amount
-----------------------------------------------------------
Whiteboard (4x3 ft)              15     Rs.2,200   Rs.33,000
Marker Pens (Box of 10)          30       Rs.450   Rs.13,500
Duster (Magnetic)                15       Rs.180    Rs.2,700
Projector Screen (6ft)            5     Rs.4,800   Rs.24,000

Subtotal:                                          Rs.73,200
GST @ 18%:                                         Rs.13,176
Total:                                             Rs.86,376

Terms: Advance payment received.
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Sharma & Sons Trading Co.",
            invoice_number="SST-2024-0089",
            date="2024-01-22",
            total_amount=86376.00,
            currency="INR",
            tax_amount=13176.00,
            subtotal=73200.00,
            discount=0.0,
            due_date="",
            payment_terms="Advance payment",
            line_items=[
                LineItem(description="Whiteboard (4x3 ft)", quantity=15, unit_price=2200.00, amount=33000.00),
                LineItem(description="Marker Pens (Box of 10)", quantity=30, unit_price=450.00, amount=13500.00),
                LineItem(description="Duster (Magnetic)", quantity=15, unit_price=180.00, amount=2700.00),
                LineItem(description="Projector Screen (6ft)", quantity=5, unit_price=4800.00, amount=24000.00),
            ],
        ),
    ),

    Invoice(
        id="IND-003",
        difficulty="easy",
        raw_text="""
CLEANZONE FACILITY SERVICES
Regd. Office: Plot 8, MIDC Andheri East, Mumbai 400093
GSTIN: 27AABCC9012E1Z7

Tax Invoice No: CZ/MUM/2024/0321
Invoice Date: 08-Feb-2024

Bill To:
  WeWork India Management Pvt Ltd
  Chromium, Jogeshwari East, Mumbai

Particulars                               Amount (Rs.)
------------------------------------------------------
Monthly housekeeping (Feb 2024)           1,50,000.00
Deep cleaning - 3rd floor                    35,000.00
Pest control service                         12,000.00

Subtotal                                  1,97,000.00
IGST @ 18%                                   35,460.00
Grand Total                               2,32,460.00

Payment Terms: Net 15
Due: 23-Feb-2024
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="CleanZone Facility Services",
            invoice_number="CZ/MUM/2024/0321",
            date="2024-02-08",
            total_amount=232460.00,
            currency="INR",
            tax_amount=35460.00,
            subtotal=197000.00,
            discount=0.0,
            due_date="2024-02-23",
            payment_terms="Net 15",
            line_items=[
                LineItem(description="Monthly housekeeping (Feb 2024)", quantity=1, unit_price=150000.00, amount=150000.00),
                LineItem(description="Deep cleaning - 3rd floor", quantity=1, unit_price=35000.00, amount=35000.00),
                LineItem(description="Pest control service", quantity=1, unit_price=12000.00, amount=12000.00),
            ],
        ),
    ),

    Invoice(
        id="IND-004",
        difficulty="easy",
        raw_text="""
Priya's Catering Services
12, Anna Nagar, Chennai 600040
GSTIN: 33AABCP3456G1Z1

Invoice

Inv No: PCS/CHN/1045
Date: 10 March 2024

Client: TCS, Siruseri IT Park

Item                                Qty     Rate      Total
-------------------------------------------------------------
Lunch meals (veg thali)             200   Rs.180    Rs.36,000
Lunch meals (non-veg thali)         100   Rs.250    Rs.25,000
Evening snacks + tea                300    Rs.75    Rs.22,500
Mineral water bottles               300    Rs.20     Rs.6,000

                                Subtotal:           Rs.89,500
                                GST (5%):            Rs.4,475
                                Total:              Rs.93,975

Payment: Due on receipt
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Priya's Catering Services",
            invoice_number="PCS/CHN/1045",
            date="2024-03-10",
            total_amount=93975.00,
            currency="INR",
            tax_amount=4475.00,
            subtotal=89500.00,
            discount=0.0,
            due_date="",
            payment_terms="Due on receipt",
            line_items=[
                LineItem(description="Lunch meals (veg thali)", quantity=200, unit_price=180.00, amount=36000.00),
                LineItem(description="Lunch meals (non-veg thali)", quantity=100, unit_price=250.00, amount=25000.00),
                LineItem(description="Evening snacks + tea", quantity=300, unit_price=75.00, amount=22500.00),
                LineItem(description="Mineral water bottles", quantity=300, unit_price=20.00, amount=6000.00),
            ],
        ),
    ),

    # ── INDIA MEDIUM (3) ─────────────────────────────────────────────────────

    Invoice(
        id="IND-005",
        difficulty="medium",
        raw_text="""
SAPTARISHI IT SOLUTIONS PVT. LTD.
CIN: U72200KA2018PTC112345
GSTIN: 29AABCS7890H1Z9
3rd Floor, Prestige Towers, Koramangala, Bengaluru 560034

TAX INVOICE (INTER-STATE SUPPLY)

Invoice No: SIT/2024-25/EXP/0042
Place of Supply: Maharashtra (27)
Date of Issue: 28/02/2024

Billed To:                          Shipped To:
Reliance Jio Infocomm Ltd           Same
Navi Mumbai, MH 400710
GSTIN: 27AABCR9876J1Z2

HSN     Description                          Qty    Unit Price     Taxable Value
998314  Cloud infrastructure setup             1    4,50,000      4,50,000.00
998313  DevOps consulting (per day)           20       18,000      3,60,000.00
998316  Annual maintenance contract            1    1,20,000      1,20,000.00
998319  Security audit & penetration test      1       85,000         85,000.00

                                              Taxable Amount:     10,15,000.00
                                    IGST @ 18%:                    1,82,700.00
                                    Total Invoice Value:          11,97,700.00
                              (Rupees Eleven Lakh Ninety-Seven Thousand Seven Hundred Only)

5% early payment discount if paid within 10 days: Rs.59,885.00
Net payable (if early): Rs.11,37,815.00

Standard Terms: Net 45
Due Date: 13/04/2024

E-Invoice IRN: a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Saptarishi IT Solutions Pvt. Ltd.",
            invoice_number="SIT/2024-25/EXP/0042",
            date="2024-02-28",
            total_amount=1197700.00,
            currency="INR",
            tax_amount=182700.00,
            subtotal=1015000.00,
            discount=59885.00,
            due_date="2024-04-13",
            payment_terms="Net 45",
            line_items=[
                LineItem(description="Cloud infrastructure setup", quantity=1, unit_price=450000.00, amount=450000.00),
                LineItem(description="DevOps consulting (per day)", quantity=20, unit_price=18000.00, amount=360000.00),
                LineItem(description="Annual maintenance contract", quantity=1, unit_price=120000.00, amount=120000.00),
                LineItem(description="Security audit & penetration test", quantity=1, unit_price=85000.00, amount=85000.00),
            ],
        ),
    ),

    Invoice(
        id="IND-006",
        difficulty="medium",
        raw_text="""
GUPTA PHARMACEUTICALS LTD.
GSTIN: 09AABCG2345K1Z6
Sector 62, Noida, Uttar Pradesh 201301

--- TAX INVOICE (INTRA-STATE) ---

Invoice: GP/NOI/24/2781
Dt: 05.03.2024
Reverse Charge: No

Buyer:
  Apollo Pharmacy, Connaught Place, New Delhi 110001
  GSTIN: 07AABCA1111L1Z4

Sr  HSN    Item                        Batch    Expiry    Qty   MRP     Rate    Amt (Rs.)
1   3004   Paracetamol 500mg (strip)   BT2401   03/2026   500   32     22.40   11,200
2   3004   Amoxicillin 250mg (strip)   BX2389   06/2025   200   85     59.50   11,900
3   3004   ORS Sachets (box of 25)     OR2410   12/2025   100   120    84.00    8,400
4   3006   Betadine Solution 100ml     BD2455   09/2025   150   95     66.50    9,975
5   3005   B-Complex tablets (bottle)  BC2402   01/2026   300   68     47.60   14,280

                                                    Subtotal:         55,755.00
                                          Trade discount (8%):        -4,460.40
                                                 After disc.:        51,294.60
                                            CGST @ 6%:                3,077.68
                                            SGST @ 6%:                3,077.68
                                             Total:                  57,449.96
                                       Rounded off:                  57,450.00

Terms: 60 days credit
Due: 04-May-2024
Drug License: DL-20B-1234567
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Gupta Pharmaceuticals Ltd.",
            invoice_number="GP/NOI/24/2781",
            date="2024-03-05",
            total_amount=57450.00,
            currency="INR",
            tax_amount=6155.36,
            subtotal=55755.00,
            discount=4460.40,
            due_date="2024-05-04",
            payment_terms="Net 60",
            line_items=[
                LineItem(description="Paracetamol 500mg (strip)", quantity=500, unit_price=22.40, amount=11200.00),
                LineItem(description="Amoxicillin 250mg (strip)", quantity=200, unit_price=59.50, amount=11900.00),
                LineItem(description="ORS Sachets (box of 25)", quantity=100, unit_price=84.00, amount=8400.00),
                LineItem(description="Betadine Solution 100ml", quantity=150, unit_price=66.50, amount=9975.00),
                LineItem(description="B-Complex tablets (bottle)", quantity=300, unit_price=47.60, amount=14280.00),
            ],
        ),
    ),

    Invoice(
        id="IND-007",
        difficulty="medium",
        raw_text="""
FREELANCE INVOICE

Ananya Krishnamurthy
UX Designer & Brand Consultant
ananya.k@designstudio.in | PAN: ABCPK1234F

Invoice No: AK/FY24/019
Date: 20-Mar-2024

Client:
  Zomato Ltd., 12th Main, Indiranagar, Bengaluru

Project: Zomato Gold app redesign (Phase 2)

Sl  Description                               Hours    Rate/Hr     Amount
1   User research & competitor analysis          24     2,500      60,000
2   Wireframing & prototyping (Figma)            40     2,500    1,00,000
3   Visual design - 12 screens                   32     3,000       96,000
4   Design system documentation                  16     2,500       40,000
5   Client presentations & revisions             12     2,000       24,000

                                      Total hours: 124
                                      Subtotal:                  3,20,000
                              Loyalty discount (5%):               -16,000
                                   Adjusted total:               3,04,000
                    TDS will be deducted by client @ 10%

Amount payable (before TDS): Rs.3,04,000.00
Expected TDS deduction:       Rs.30,400.00
Net receivable:              Rs.2,73,600.00

Terms: Net 21
Due: 10-Apr-2024
UPI: ananyak@okhdfc
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Ananya Krishnamurthy",
            invoice_number="AK/FY24/019",
            date="2024-03-20",
            total_amount=304000.00,
            currency="INR",
            tax_amount=0.0,
            subtotal=320000.00,
            discount=16000.00,
            due_date="2024-04-10",
            payment_terms="Net 21",
            line_items=[
                LineItem(description="User research & competitor analysis", quantity=24, unit_price=2500.00, amount=60000.00),
                LineItem(description="Wireframing & prototyping (Figma)", quantity=40, unit_price=2500.00, amount=100000.00),
                LineItem(description="Visual design - 12 screens", quantity=32, unit_price=3000.00, amount=96000.00),
                LineItem(description="Design system documentation", quantity=16, unit_price=2500.00, amount=40000.00),
                LineItem(description="Client presentations & revisions", quantity=12, unit_price=2000.00, amount=24000.00),
            ],
        ),
    ),

    # ── INDIA HARD (2) ───────────────────────────────────────────────────────

    Invoice(
        id="IND-008",
        difficulty="hard",
        raw_text="""
---  SCANNED / OCR - QUALITY: POOR  ---

BHARAT HEAVY ELECTRICALS LIMITED
(A Govt. of India Undertaking)
BHEL House, Siri Fort, New Delhi - ll0049
GSTIN: 07AAACB5765FlZl      << OCR may confuse l/1 and 0/O >>

PROFORMA lNVOICE

Ref: BHEL/NR/PIV/2024/00893
Dt of Issue: l2.0l.2024
Valid until: l2.04.2024

Purchaser:
  NTPC Vldhyanchal Super Thermal Power Stn   (OCR: Vi -> Vl)
  Singrauli, Madhya Pradesh
  GSTlN: 23AAACN4567GlZ8

S.No  Descrlption                                  Qty   Unlt Pr (Rs.)     Amount (Rs.)
1     500MW Steam Turblne Rotor Blade Set           2    45,00,000.00    90,00,000.00
2     Generator Excitation System (Retrofit)         1    28,50,000.00    28,50,000.00
3     Control Panel - Mark Vl upgrade                4     6,75,000.00    27,00,000.00
4     lnstallation & Commissioning (per unit)        2    12,00,000.00    24,00,000.00
5     Transportation (ODC - oversize cargo)           1     8,40,000.00     8,40,000.00

                                          Subtotal:                  1,77,90,000.00
                                     IGST @ l8%:                       32,02,200.00
                                     TOTAL:                          2,09,92,200.00

    (Rupees Two Crore Nine Lakh Ninety-Two Thousand Two Hundred Only)

Payment Schedule:
  - 30% advance against proforma
  - 60% against delivery
  - l0% after commissioning
Terms: As per contract NTPC/PROC/2023/4567
Due Date: 12-Feb-2024 (advance portion)
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Bharat Heavy Electricals Limited",
            invoice_number="BHEL/NR/PIV/2024/00893",
            date="2024-01-12",
            total_amount=20992200.00,
            currency="INR",
            tax_amount=3202200.00,
            subtotal=17790000.00,
            discount=0.0,
            due_date="2024-02-12",
            payment_terms="30% advance, 60% delivery, 10% commissioning",
            line_items=[
                LineItem(description="500MW Steam Turbine Rotor Blade Set", quantity=2, unit_price=4500000.00, amount=9000000.00),
                LineItem(description="Generator Excitation System (Retrofit)", quantity=1, unit_price=2850000.00, amount=2850000.00),
                LineItem(description="Control Panel - Mark VI upgrade", quantity=4, unit_price=675000.00, amount=2700000.00),
                LineItem(description="Installation & Commissioning (per unit)", quantity=2, unit_price=1200000.00, amount=2400000.00),
                LineItem(description="Transportation (ODC - oversize cargo)", quantity=1, unit_price=840000.00, amount=840000.00),
            ],
        ),
    ),

    Invoice(
        id="IND-009",
        difficulty="hard",
        raw_text="""
CONSOLIDATED GST INVOICE + CREDIT NOTE

TATA CONSULTANCY SERVICES LIMITED
TCS House, Ravindra Nagar Annexe, Fort, Mumbai 400001
GSTIN: 27AAACT2727Q1ZV | CIN: L22210MH1995PLC084781

Invoice No: TCS/MUM/FY24/CN-0482
Original Invoice: TCS/MUM/FY24/SI-3291 dt 01-Jan-2024
Date: 15-Mar-2024
Type: Revised Invoice / Credit Note

Client: State Bank of India
        Corporate Centre, Nariman Point, Mumbai
        GSTIN: 27AAACS8577K1ZD

A. ORIGINAL CHARGES (from SI-3291):
SAC     Service                              Units    Rate (Rs.)      Amount (Rs.)
998314  Core Banking Migration - Phase 3     1        2,80,00,000   2,80,00,000
998313  On-site consultants (man-months)     48          3,25,000   1,56,00,000
998316  Infra managed services (Q4 FY24)      1         45,00,000      45,00,000
998319  Cybersecurity assessment              1         18,50,000      18,50,000

B. CREDIT ADJUSTMENTS:
  Scope reduction (Phase 3 module C dropped)                       -35,00,000
  Volume discount (>40 man-months @ 5%)                             -7,80,000

                              Original subtotal:                 4,99,50,000.00
                              Total credits:                       -42,80,000.00
                              Revised subtotal:                  4,56,70,000.00
                              IGST @ 18%:                           82,20,600.00
                              Revised Total:                     5,38,90,600.00
                              Less: Already paid against SI-3291: 5,87,41,000.00
                              CREDIT DUE TO CLIENT:               -48,50,400.00

    (Credit Note value: Rupees Forty-Eight Lakh Fifty Thousand Four Hundred Only)

Terms: Credit to be adjusted against next quarter invoice
Ref PO: SBI/IT/2023/PROC/00891
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Tata Consultancy Services Limited",
            invoice_number="TCS/MUM/FY24/CN-0482",
            date="2024-03-15",
            total_amount=53890600.00,
            currency="INR",
            tax_amount=8220600.00,
            subtotal=49950000.00,
            discount=4280000.00,
            due_date="",
            payment_terms="Credit adjusted against next quarter",
            line_items=[
                LineItem(description="Core Banking Migration - Phase 3", quantity=1, unit_price=28000000.00, amount=28000000.00),
                LineItem(description="On-site consultants (man-months)", quantity=48, unit_price=325000.00, amount=15600000.00),
                LineItem(description="Infra managed services (Q4 FY24)", quantity=1, unit_price=4500000.00, amount=4500000.00),
                LineItem(description="Cybersecurity assessment", quantity=1, unit_price=1850000.00, amount=1850000.00),
            ],
        ),
    ),

    # ── INTERNATIONAL EASY (1) ───────────────────────────────────────────────

    Invoice(
        id="INT-001",
        difficulty="easy",
        raw_text="""
INVOICE

Vendor: Acme Office Supplies Inc.
123 Commerce Blvd, Austin TX 78701, USA

Invoice Number: INV-2024-0012
Date: 2024-03-15
Bill To: TechCorp LLC

Description                 Qty    Unit Price    Amount
---------------------------------------------------------
A4 Printer Paper (Box)       10      $24.99      $249.90
Black Ink Cartridge           5      $35.00      $175.00
Desk Organizer                3      $18.50       $55.50

                                     Subtotal:   $480.40
                                     Tax (8%):    $38.43
                                     TOTAL:      $518.83

Payment Terms: Net 30
Due Date: 2024-04-14
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Acme Office Supplies Inc.",
            invoice_number="INV-2024-0012",
            date="2024-03-15",
            total_amount=518.83,
            currency="USD",
            tax_amount=38.43,
            subtotal=480.40,
            discount=0.0,
            due_date="2024-04-14",
            payment_terms="Net 30",
            line_items=[
                LineItem(description="A4 Printer Paper (Box)", quantity=10, unit_price=24.99, amount=249.90),
                LineItem(description="Black Ink Cartridge", quantity=5, unit_price=35.00, amount=175.00),
                LineItem(description="Desk Organizer", quantity=3, unit_price=18.50, amount=55.50),
            ],
        ),
    ),

    # ── INTERNATIONAL MEDIUM (3) ─────────────────────────────────────────────

    Invoice(
        id="INT-002",
        difficulty="medium",
        raw_text="""
RECHNUNG / INVOICE

Von: Schmidt & Weber GmbH
     Industriestr. 42, 80331 Muenchen

Rechnungsnr: SW-DE-2024-1187
Datum: 18.02.2024

An: EuroTech Solutions Ltd.

Pos  Beschreibung               Menge  Einzelpreis    Gesamt
1    Hydraulikpumpe HP-300         2    EUR 1,245.00   EUR 2,490.00
2    Dichtungsset (Kompl.)        10    EUR    38.50   EUR   385.00
3    Express-Versand               1    EUR   120.00   EUR   120.00

                              Nettobetrag:   EUR 2,995.00
                              MwSt (19%):    EUR   569.05
                              Gesamtbetrag:  EUR 3,564.05

Zahlungsziel: 45 Tage netto
Faellig am: 03.04.2024
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Schmidt & Weber GmbH",
            invoice_number="SW-DE-2024-1187",
            date="2024-02-18",
            total_amount=3564.05,
            currency="EUR",
            tax_amount=569.05,
            subtotal=2995.00,
            discount=0.0,
            due_date="2024-04-03",
            payment_terms="Net 45",
            line_items=[
                LineItem(description="Hydraulikpumpe HP-300", quantity=2, unit_price=1245.00, amount=2490.00),
                LineItem(description="Dichtungsset (Kompl.)", quantity=10, unit_price=38.50, amount=385.00),
                LineItem(description="Express-Versand", quantity=1, unit_price=120.00, amount=120.00),
            ],
        ),
    ),

    Invoice(
        id="INT-003",
        difficulty="medium",
        raw_text="""
GlobalShip Logistics PLC
Unit 7, Docklands Business Park, London E14 9GE, UK

TAX INVOICE
Ref: GS/2024/UK/00482
Invoice date: 7th March 2024

Customer: Brighton Imports Ltd

Description                             Qty     Rate (GBP)    Amount (GBP)
Sea freight - Shanghai to Felixstowe     1     4,200.00       4,200.00
Customs clearance & documentation        1       350.00         350.00
Warehouse storage (per week)             3       175.00         525.00
Local delivery (within 50mi)             1       280.00         280.00

                                              Subtotal     5,355.00
                                              VAT @ 20%    1,071.00
                                              TOTAL        6,426.00

Payment terms: 30 days from invoice date
Due date: 6 April 2024
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="GlobalShip Logistics PLC",
            invoice_number="GS/2024/UK/00482",
            date="2024-03-07",
            total_amount=6426.00,
            currency="GBP",
            tax_amount=1071.00,
            subtotal=5355.00,
            discount=0.0,
            due_date="2024-04-06",
            payment_terms="Net 30",
            line_items=[
                LineItem(description="Sea freight - Shanghai to Felixstowe", quantity=1, unit_price=4200.00, amount=4200.00),
                LineItem(description="Customs clearance & documentation", quantity=1, unit_price=350.00, amount=350.00),
                LineItem(description="Warehouse storage (per week)", quantity=3, unit_price=175.00, amount=525.00),
                LineItem(description="Local delivery (within 50mi)", quantity=1, unit_price=280.00, amount=280.00),
            ],
        ),
    ),

    Invoice(
        id="INT-004",
        difficulty="medium",
        raw_text="""
  ** FACTURA / INVOICE **

  Proveedor: Soluciones Digitales MX S.A. de C.V.
  RFC: SDM-180523-AB9
  Av. Reforma 222, Col. Juarez, CDMX

  Folio: FE-2024-00893
  Fecha de emision: 15/03/2024

  Cliente: RetailMax Corp (USA)

  Concepto                      Cant.   P. Unit (MXN)   Importe
  Desarrollo web (horas)          80      $850.00       $68,000.00
  Hosting anual                    1    $5,400.00        $5,400.00
  Soporte tecnico mensual          3    $2,200.00        $6,600.00

                                       Subtotal:    $80,000.00
                                       IVA (16%):   $12,800.00
                                       Total:       $92,800.00

  Condiciones: Pago a 60 dias
  Vencimiento: 14/05/2024
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Soluciones Digitales MX S.A. de C.V.",
            invoice_number="FE-2024-00893",
            date="2024-03-15",
            total_amount=92800.00,
            currency="MXN",
            tax_amount=12800.00,
            subtotal=80000.00,
            discount=0.0,
            due_date="2024-05-14",
            payment_terms="Net 60",
            line_items=[
                LineItem(description="Desarrollo web (horas)", quantity=80, unit_price=850.00, amount=68000.00),
                LineItem(description="Hosting anual", quantity=1, unit_price=5400.00, amount=5400.00),
                LineItem(description="Soporte tecnico mensual", quantity=3, unit_price=2200.00, amount=6600.00),
            ],
        ),
    ),

    # ── INTERNATIONAL HARD (2) ───────────────────────────────────────────────

    Invoice(
        id="INT-005",
        difficulty="hard",
        raw_text="""
---  SCANNED DOCUMENT  ---

MATSUOKA IND.  CO., LTD
2-14-5 Nihonbashi, Chuo-ku, Tokyo 103-0027, Japan

COMMERCIAL INVOICE

lnv. No:  MIC-EXP-2024-0091        << note: possible OCR error >>
Dt: 2024/01/28

Consignee: PacificRim Trading LLC (USA)

Item Code   Description                    Qty    Unit Pr (JPY)    Amt (JPY)
PKG-A100    Precision bearing set           50       8,200       410,000
PKG-B220    Carbon fiber composite sheet    20      15,750       315,000
PKG-C050    Titanium fastener kit          100         920        92,000
            Wooden crate packing             3       4,500        13,500

                                        Subtotal:     830,500
                                        Consumption tax (l0%):  83,050
                                        Freight (FOB Tokyo):    45,000
                                        TOTAL:        958,550

Terms: T/T 50% advance, 50% against B/L
Ship by: 2024/02/15
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Matsuoka Ind. Co., Ltd",
            invoice_number="MIC-EXP-2024-0091",
            date="2024-01-28",
            total_amount=958550.00,
            currency="JPY",
            tax_amount=83050.00,
            subtotal=830500.00,
            discount=0.0,
            due_date="",
            payment_terms="T/T 50% advance, 50% against B/L",
            line_items=[
                LineItem(description="Precision bearing set", quantity=50, unit_price=8200.00, amount=410000.00),
                LineItem(description="Carbon fiber composite sheet", quantity=20, unit_price=15750.00, amount=315000.00),
                LineItem(description="Titanium fastener kit", quantity=100, unit_price=920.00, amount=92000.00),
                LineItem(description="Wooden crate packing", quantity=3, unit_price=4500.00, amount=13500.00),
            ],
        ),
    ),

    Invoice(
        id="INT-006",
        difficulty="hard",
        raw_text="""
PROFORMA INVOICE / TAX INVOICE
ABN: 51 824 753 556

AURORA ENGINEERING PTY LTD
18 Harbour Esplanade, Melbourne VIC 3008, Australia

Invoice: AE-2024-AU-0334
Tax Date: 28 February 2024

Client: SteelWorks Pacific (NZ)

Ref   Description                               Hrs/Qty   Rate (AUD)    Ex-GST
E-101 Structural analysis - warehouse phase 2      120     $185.00     $22,200.00
E-102 Seismic assessment report                      1   $4,800.00      $4,800.00
E-103 Site inspection visits (Melbourne)              4     $650.00      $2,600.00
T-001 Travel expenses (flights MEL-AKL rtn)           2     $890.00      $1,780.00
M-001 3D modeling software license (monthly)          3     $420.00      $1,260.00

                                               Subtotal (ex-GST):   $32,640.00
                                     Early payment discount (5%):    -$1,632.00
                                            Adjusted subtotal:       $31,008.00
                                                    GST (10%):        $3,100.80
                                                  TOTAL (AUD):       $34,108.80

Terms: 2% 10 Net 60
Due: 28 April 2024
Bank: ANZ Melbourne / BSB: 013-000 / Acc: 4829-17350
""",
        ground_truth=InvoiceGroundTruth(
            vendor_name="Aurora Engineering Pty Ltd",
            invoice_number="AE-2024-AU-0334",
            date="2024-02-28",
            total_amount=34108.80,
            currency="AUD",
            tax_amount=3100.80,
            subtotal=32640.00,
            discount=1632.00,
            due_date="2024-04-28",
            payment_terms="2% 10 Net 60",
            line_items=[
                LineItem(description="Structural analysis - warehouse phase 2", quantity=120, unit_price=185.00, amount=22200.00),
                LineItem(description="Seismic assessment report", quantity=1, unit_price=4800.00, amount=4800.00),
                LineItem(description="Site inspection visits (Melbourne)", quantity=4, unit_price=650.00, amount=2600.00),
                LineItem(description="Travel expenses (flights MEL-AKL rtn)", quantity=2, unit_price=890.00, amount=1780.00),
                LineItem(description="3D modeling software license (monthly)", quantity=3, unit_price=420.00, amount=1260.00),
            ],
        ),
    ),
]


# Task Configurations

TASK_CONFIGS = {
    "basic_extraction": {
        "description": "Extract vendor name, invoice number, date, and total amount from clean invoices.",
        "invoice_count": 5,
        "difficulty_filter": ["easy"],
        "graded_fields": ["vendor_name", "invoice_number", "date", "total_amount"],
        "grade_line_items": False,
        "difficulty": "easy",
    },
    "detailed_extraction": {
        "description": "Extract all core fields plus currency, tax, and line items from varied invoices.",
        "invoice_count": 8,
        "difficulty_filter": ["easy", "medium"],
        "graded_fields": ["vendor_name", "invoice_number", "date", "total_amount",
                          "currency", "tax_amount", "subtotal"],
        "grade_line_items": True,
        "difficulty": "medium",
    },
    "full_extraction": {
        "description": "Extract every field including discounts, payment terms, and due dates from complex invoices.",
        "invoice_count": 12,
        "difficulty_filter": ["easy", "medium", "hard"],
        "graded_fields": ["vendor_name", "invoice_number", "date", "total_amount",
                          "currency", "tax_amount", "subtotal", "discount",
                          "due_date", "payment_terms"],
        "grade_line_items": True,
        "difficulty": "hard",
    },
}


# Grader

def _clamp(v: float) -> float:
    """Return v clamped strictly inside (0, 1) — never 0.0 or 1.0."""
    return round(min(0.9999, max(0.0001, v)), 4)


def _normalize_str(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def _fuzzy_str_match(predicted: str, truth: str) -> float:
    p = _normalize_str(predicted)
    t = _normalize_str(truth)
    if not p or not t:
        return _clamp(0.0)
    if p == t:
        return _clamp(1.0)
    if p in t or t in p:
        return _clamp(0.7)
    p_tokens = set(p.split())
    t_tokens = set(t.split())
    if not t_tokens:
        return _clamp(0.0)
    overlap = len(p_tokens & t_tokens) / len(t_tokens)
    if overlap >= 0.6:
        return _clamp(0.5)
    return _clamp(0.0)


def _match_date(predicted: str, truth: str) -> float:
    if not predicted or not truth:
        return _clamp(0.0)

    def _parse_date(s: str) -> Optional[str]:
        s = s.strip().replace("/", "-").replace(".", "-")
        m = re.match(r'(\d{4})-(\d{1,2})-(\d{1,2})', s)
        if m:
            return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        m = re.match(r'(\d{1,2})-(\d{1,2})-(\d{4})', s)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mo > 12:
                d, mo = mo, d
            return f"{y:04d}-{mo:02d}-{d:02d}"
        return None

    p = _parse_date(predicted)
    t = _parse_date(truth)
    if p and t and p == t:
        return _clamp(1.0)
    if _normalize_str(predicted) == _normalize_str(truth):
        return _clamp(0.8)
    return _clamp(0.0)


def _match_amount(predicted: Optional[float], truth: float) -> float:
    if predicted is None:
        return _clamp(0.0)
    try:
        p = float(predicted)
    except (TypeError, ValueError):
        return _clamp(0.0)
    if truth == 0.0:
        return _clamp(1.0) if p == 0.0 else _clamp(0.0)
    if abs(p - truth) < 0.01:
        return _clamp(1.0)
    if abs(p - truth) / abs(truth) < 0.01:
        return _clamp(0.8)
    if abs(p - truth) / abs(truth) < 0.05:
        return _clamp(0.4)
    return _clamp(0.0)


def _score_line_items(predicted: List[Dict], truth: List[LineItem]) -> float:
    if not truth:
        return _clamp(1.0) if not predicted else _clamp(0.5)
    if not predicted:
        return _clamp(0.0)

    truth_matched = [False] * len(truth)
    total_score = 0.0

    for pred in predicted:
        best_score = 0.0
        best_idx = -1
        p_desc = pred.get("description", "")
        p_amt = pred.get("amount", 0)
        try:
            p_amt = float(p_amt)
        except (TypeError, ValueError):
            p_amt = 0.0

        for i, t in enumerate(truth):
            if truth_matched[i]:
                continue
            desc_score = _fuzzy_str_match(p_desc, t.description)
            amt_score = _match_amount(p_amt, t.amount)
            combo = 0.4 * desc_score + 0.6 * amt_score
            if combo > best_score:
                best_score = combo
                best_idx = i

        if best_idx >= 0 and best_score > 0.2:
            truth_matched[best_idx] = True
            total_score += best_score

    recall = total_score / len(truth)
    precision_penalty = max(0, len(predicted) - len(truth)) * 0.1
    return _clamp(recall - precision_penalty)


def grade_action(action: Action, invoice: Invoice, task_config: dict) -> RewardBreakdown:
    gt = invoice.ground_truth
    breakdown = RewardBreakdown()
    graded = task_config["graded_fields"]

    field_funcs = {
        "vendor_name":    lambda: _fuzzy_str_match(action.vendor_name, gt.vendor_name),
        "invoice_number": lambda: _fuzzy_str_match(action.invoice_number, gt.invoice_number),
        "date":           lambda: _match_date(action.date, gt.date),
        "total_amount":   lambda: _match_amount(action.total_amount, gt.total_amount),
        "currency":       lambda: _clamp(1.0) if action.currency.upper().strip() == gt.currency.upper() else _clamp(0.0),
        "tax_amount":     lambda: _match_amount(action.tax_amount, gt.tax_amount),
        "subtotal":       lambda: _match_amount(action.subtotal, gt.subtotal),
        "discount":       lambda: _match_amount(action.discount, gt.discount),
        "due_date":       lambda: _match_date(action.due_date, gt.due_date) if gt.due_date else (_clamp(1.0) if not action.due_date else _clamp(0.5)),
        "payment_terms":  lambda: _fuzzy_str_match(action.payment_terms, gt.payment_terms),
    }

    for field in graded:
        if field in field_funcs:
            breakdown.field_scores[field] = field_funcs[field]()

    if task_config["grade_line_items"]:
        breakdown.line_items_score = _score_line_items(action.line_items, gt.line_items)

    non_empty = sum(1 for f in graded if breakdown.field_scores.get(f, 0) > 0)
    if non_empty == 0:
        breakdown.penalty = 0.2

    field_avg = sum(breakdown.field_scores.values()) / max(len(breakdown.field_scores), 1)
    if task_config["grade_line_items"]:
        raw = 0.6 * field_avg + 0.4 * breakdown.line_items_score
    else:
        raw = field_avg

    breakdown.total = _clamp(raw - breakdown.penalty)
    return breakdown


# Environment

class InvoiceExtractionEnv:
    """OpenEnv-compliant Invoice Data Extraction environment."""

    def __init__(self, task: str = "basic_extraction", seed: int = 42):
        if task not in TASK_CONFIGS:
            raise ValueError(f"Unknown task: {task}. Choose from {list(TASK_CONFIGS.keys())}")
        self.task_name = task
        self.task_config = TASK_CONFIGS[task]
        self.seed = seed
        self._rng = random.Random(seed)
        self._invoices: List[Invoice] = []
        self._current_idx: int = 0
        self._rewards: List[float] = []
        self._done: bool = False
        self._last_error: Optional[str] = None

    def reset(self) -> dict:
        self._rng = random.Random(self.seed)
        pool = [inv for inv in INVOICE_CORPUS
                if inv.difficulty in self.task_config["difficulty_filter"]]
        self._rng.shuffle(pool)
        self._invoices = pool[: self.task_config["invoice_count"]]
        self._current_idx = 0
        self._rewards = []
        self._done = False
        self._last_error = None
        obs = self._make_observation()
        return {
            "observation": obs.model_dump(),
            "reward": _clamp(0.0),
            "done": False,
            "info": {
                "task": self.task_name,
                "difficulty": self.task_config["difficulty"],
                "total_invoices": len(self._invoices),
                "graded_fields": self.task_config["graded_fields"],
                "grade_line_items": self.task_config["grade_line_items"],
            },
        }

    def step(self, action_data: dict) -> dict:
        if self._done:
            obs = self._make_observation()
            return {"observation": obs.model_dump(), "reward": _clamp(0.0), "done": True, "info": {"error": "Episode already done."}}
        try:
            action = Action(**action_data)
        except Exception as e:
            self._last_error = f"Invalid action: {e}"
            self._rewards.append(_clamp(0.0))
            obs = self._make_observation()
            return {"observation": obs.model_dump(), "reward": _clamp(0.001), "done": False, "info": {"error": self._last_error}}
        invoice = self._invoices[self._current_idx]
        reward_obj = grade_action(action, invoice, self.task_config)
        step_reward = round(reward_obj.total, 4)
        self._rewards.append(step_reward)
        self._last_error = None
        self._current_idx += 1
        if self._current_idx >= len(self._invoices):
            self._done = True
        obs = self._make_observation()
        return {"observation": obs.model_dump(), "reward": step_reward, "done": self._done, "info": {"reward_breakdown": reward_obj.model_dump(), "invoices_processed": self._current_idx}}

    def state(self) -> dict:
        return {
            "task": self.task_name, "difficulty": self.task_config["difficulty"],
            "current_index": self._current_idx, "total_invoices": len(self._invoices),
            "rewards": list(self._rewards),
            "cumulative_score": round(sum(self._rewards) / max(len(self._rewards), 1), 4) if self._rewards else _clamp(0.0),
            "done": self._done,
        }

    def close(self):
        pass

    def _make_observation(self) -> Observation:
        if self._done or self._current_idx >= len(self._invoices):
            avg = sum(self._rewards) / max(len(self._rewards), 1) if self._rewards else _clamp(0.0)
            return Observation(current_invoice=None, invoices_remaining=0, invoices_processed=self._current_idx,
                               current_score=round(avg, 4), task_name=self.task_name, done=True, last_action_error=self._last_error)
        inv = self._invoices[self._current_idx]
        avg = sum(self._rewards) / max(len(self._rewards), 1) if self._rewards else _clamp(0.0)
        return Observation(current_invoice={"id": inv.id, "raw_text": inv.raw_text},
                           invoices_remaining=len(self._invoices) - self._current_idx,
                           invoices_processed=self._current_idx, current_score=round(avg, 4),
                           task_name=self.task_name, done=False, last_action_error=self._last_error)