"""Generate four realistic (fictional) HR policy PDFs into data/policies/.

Replace these with your real HR policy PDFs - nothing else in the project depends on this script.
Usage:  python scripts/generate_sample_pdfs.py
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "policies"

POLICIES = {
    "leave_policy.pdf": {
        "title": "Leave Policy",
        "meta": "Policy No. HR-LV-004 | Effective 1 January 2025 | Owner: Human Resources",
        "sections": [
            ("1. Purpose and Scope", [
                "1.1 Purpose. This policy sets out the types of leave available to employees of Acme Technologies India Pvt Ltd and explains how to apply for them.",
                "1.2 Applicability. It applies to all full-time employees. Contract staff and interns are governed by their individual agreements. Employees on probation accrue leave from the date of joining but may use accrued Annual Leave only after completing 90 days of service.",
                "1.3 Applying for leave. All leave must be applied for in the PeopleHub portal and approved by the reporting manager. Annual Leave of 3 or more consecutive working days must be applied for at least 5 working days in advance. Unplanned absence must be reported to the manager before 10:00 AM on the first day of absence.",
            ]),
            ("2. Annual Leave", [
                "2.1 Annual leave entitlement. Each full-time employee is entitled to 24 days of paid Annual Leave per calendar year, accrued at 2 days per month.",
                "2.2 Carry forward. Up to 10 unused Annual Leave days may be carried forward to the next calendar year. Any balance above 10 days lapses on 31 December.",
                "2.3 Encashment. Accrued Annual Leave is encashed at basic salary on separation, up to a maximum of 34 days. Leave cannot be encashed while the employee is in service.",
                "2.4 Weekends and holidays. Public holidays and weekends that fall within a period of Annual Leave are not counted as leave days.",
            ]),
            ("3. Sick Leave", [
                "3.1 Sick leave entitlement. Employees receive 12 days of paid Sick Leave per calendar year, credited on 1 January and pro-rated for new joiners.",
                "3.2 Medical certificate. A medical certificate from a registered medical practitioner is required if Sick Leave exceeds 2 consecutive days.",
                "3.3 Carry forward. Unused Sick Leave does not carry forward and cannot be encashed.",
            ]),
            ("4. Casual Leave", [
                "4.1 Casual leave entitlement. Employees receive 8 days of Casual Leave per calendar year for short personal matters.",
                "4.2 Casual leave limits. A maximum of 3 consecutive days of Casual Leave may be taken at a time, and Casual Leave cannot be combined with Sick Leave.",
            ]),
            ("5. Parental Leave", [
                "5.1 Maternity leave. Female employees are entitled to 26 weeks of paid maternity leave for the first two children and 12 weeks for the third and subsequent children, in line with the Maternity Benefit Act. Leave may begin up to 8 weeks before the expected date of delivery.",
                "5.2 Paternity leave. Male employees are entitled to 10 working days of paid paternity leave, which must be taken within 6 months of the child's birth.",
                "5.3 Adoption leave. An employee who legally adopts a child below the age of 3 months is entitled to 12 weeks of paid adoption leave.",
                "5.4 Miscarriage leave. An employee is entitled to 6 weeks of paid leave following a miscarriage, supported by medical proof.",
            ]),
            ("6. Other Leave", [
                "6.1 Bereavement leave. Employees are granted 5 paid days on the death of an immediate family member (spouse, child, parent, sibling or parent-in-law).",
                "6.2 Marriage leave. Employees are granted 5 paid days of marriage leave once during their tenure, applied for at least 14 days in advance.",
                "6.3 Compensatory off. An employee who works on a weekend or public holiday with prior manager approval earns one compensatory off day, which must be used within 60 days of being earned.",
                "6.4 Leave without pay. Up to 30 days of unpaid leave may be granted in a calendar year with approval from the Department Head and HR, and only after all paid leave has been exhausted.",
                "6.5 Public holidays. Acme observes 12 public holidays per year. The list is published on PeopleHub every December. Employees may also choose 2 optional holidays from a list of 6.",
            ]),
        ],
    },
    "travel_expense_policy.pdf": {
        "title": "Travel and Expense Policy",
        "meta": "Policy No. HR-TR-007 | Effective 1 April 2025 | Owner: Finance and Human Resources",
        "sections": [
            ("1. Scope and Approvals", [
                "1.1 Applicability. This policy applies to all business travel undertaken by Acme employees on company business.",
                "1.2 Travel approval. Domestic travel must be requested in TravelDesk at least 7 days before departure. International travel must be requested at least 21 days before departure and requires Form T-12 (International Travel Authorisation) signed by the Department Head.",
                "1.3 Booking channel. All flights and hotels must be booked through TravelDesk to obtain corporate rates. Tickets booked outside TravelDesk are reimbursed only up to the TravelDesk fare.",
            ]),
            ("2. Air and Rail Travel", [
                "2.1 Air travel class. Economy class applies to all flights. Business class is permitted only for flights longer than 6 hours and only for employees at Director level and above, or with written VP approval.",
                "2.2 Rail travel. Employees may travel by AC 2-tier (2A) on overnight journeys and AC Chair Car on daytime journeys.",
                "2.3 Cancellations. Non-refundable cancellation charges caused by personal reasons are borne by the employee.",
            ]),
            ("3. Accommodation", [
                "3.1 Hotel limits per night. Metro cities (Delhi, Mumbai, Bengaluru, Chennai, Hyderabad, Kolkata and Pune): INR 8,000. Other Indian cities: INR 5,500. International: USD 200 in the US and Europe and USD 150 in Asia. These limits exclude taxes.",
                "3.2 Extended stays. Stays longer than 30 consecutive days must use serviced apartments booked through TravelDesk.",
            ]),
            ("4. Meals and Local Transport", [
                "4.1 Meal allowance. The meal allowance is INR 1,500 per day for domestic travel and USD 60 per day for international travel. The allowance is not payable for meals provided by the hotel or the client.",
                "4.2 Local transport. Cab and auto fares are reimbursed at actuals with receipts. Employees using a personal car for business are paid INR 12 per km, and for a two-wheeler INR 5 per km.",
                "4.3 Client entertainment. Client meals are reimbursed up to INR 3,000 per person per meal, with prior approval from the reporting manager.",
            ]),
            ("5. Expense Claims", [
                "5.1 Submission deadline. Submit expense claims in ExpenseHub within 15 days of completing the trip. Claims submitted after 30 days are rejected unless a VP approves the delay.",
                "5.2 Receipts. Original receipts or e-invoices are mandatory for any expense above INR 500.",
                "5.3 Reimbursement timeline. Approved claims are reimbursed within 10 working days of manager approval.",
                "5.4 Travel advance. Employees may request an advance of up to 80% of the estimated trip cost. The advance must be settled within 15 days of returning from the trip.",
            ]),
            ("6. Non-reimbursable Expenses", [
                "6.1 Items not reimbursed. Alcohol, minibar charges, traffic fines, personal entertainment, and spouse or family travel are not reimbursable.",
            ]),
            ("7. Travel Insurance and Emergencies", [
                "7.1 Travel insurance coverage. International trips are covered automatically by the group travel insurance policy, including medical emergencies up to USD 100,000 and loss of checked baggage up to USD 1,000.",
                "7.2 Emergency helpline. In an emergency abroad, call the 24x7 travel assistance line at +91-40-5550-0199 and notify HR within 24 hours.",
            ]),
        ],
    },
    "health_insurance_policy.pdf": {
        "title": "Group Health Insurance Policy",
        "meta": "Policy No. HR-IN-002 | Effective 1 January 2025 | Owner: Human Resources and Benefits",
        "sections": [
            ("1. Coverage", [
                "1.1 Base cover. Every full-time employee is covered under the Group Mediclaim policy from the date of joining, with a family floater sum insured of INR 5,00,000 for the employee, spouse and up to 2 dependent children. The premium is paid by the company.",
                "1.2 Parents cover. Dependent parents or parents-in-law can be added with a separate sum insured of INR 3,00,000. The additional premium is deducted from salary in 12 monthly instalments.",
                "1.3 Super top-up. Employees may buy a voluntary super top-up of INR 5,00,000 or INR 10,00,000 at their own cost during open enrolment.",
                "1.4 Pre-existing conditions. Pre-existing conditions are covered from day one with no waiting period.",
            ]),
            ("2. Enrolment", [
                "2.1 New joiners. New joiners must add their dependents within 30 days of joining.",
                "2.2 Life events. A new spouse or newborn child must be added within 30 days of the marriage or birth.",
                "2.3 Open enrolment. The annual open enrolment window is 1 to 15 November. Changes take effect on 1 December.",
            ]),
            ("3. Hospitalisation Benefits", [
                "3.1 Cashless treatment. Cashless treatment is available at network hospitals through the TPA MediAssist by showing the e-card. Planned hospitalisation must be intimated to MediAssist at least 48 hours before admission, and emergency admissions within 24 hours.",
                "3.2 Room rent limits. Room rent is capped at INR 5,000 per day and ICU charges at INR 10,000 per day.",
                "3.3 Pre and post hospitalisation. Expenses are covered for 30 days before and 60 days after hospitalisation.",
                "3.4 Reimbursement claims. For treatment at non-network hospitals, submit claim documents to MediAssist within 30 days of discharge.",
            ]),
            ("4. Maternity Benefits", [
                "4.1 Maternity cover. Maternity expenses are covered up to INR 75,000 for normal delivery and INR 1,00,000 for caesarean delivery, with no waiting period.",
                "4.2 Newborn cover. A newborn child is covered from day one under the family floater once added to the policy within 30 days of birth.",
            ]),
            ("5. Wellness Benefits", [
                "5.1 Health check-up. Employees aged 35 and above get one free annual health check-up. Employees below 35 get one free health check-up every 2 years.",
                "5.2 Outpatient benefit. An outpatient benefit of INR 15,000 per policy year covers doctor consultations and pharmacy bills, claimed through ExpenseHub with bills.",
                "5.3 Mental health support. Employees and dependents can use 6 free confidential counselling sessions per year through the Employee Assistance Programme.",
            ]),
            ("6. Exclusions", [
                "6.1 Not covered. Cosmetic surgery, dental treatment unless caused by an accident, infertility treatment, self-inflicted injury and experimental treatments are not covered.",
            ]),
            ("7. Life and Accident Cover", [
                "7.1 Group term life. Group term life insurance provides a benefit of 3 times annual CTC.",
                "7.2 Accidental death. An additional accidental death benefit of INR 25,00,000 is payable to the nominee.",
            ]),
        ],
    },
    "remote_work_policy.pdf": {
        "title": "Hybrid and Remote Work Policy",
        "meta": "Policy No. HR-WK-011 | Effective 1 July 2025 | Owner: Human Resources and IT",
        "sections": [
            ("1. Hybrid Work Model", [
                "1.1 Office attendance. Employees are expected to work from the office 3 days per week. Tuesday, Wednesday and Thursday are anchor days for team collaboration.",
                "1.2 Core hours. Employees must be available between 11:00 AM and 4:00 PM IST on all working days, wherever they are working from.",
                "1.3 Attendance marking. Employees must mark attendance daily on PeopleHub, including days worked from home.",
            ]),
            ("2. Work From Home Support", [
                "2.1 Home office allowance. A monthly allowance of INR 2,000 per month for broadband and utilities is paid along with salary. A one-time home office setup allowance of INR 10,000 is available after 6 months of service.",
                "2.2 Equipment. The company provides a laptop. Lost or stolen equipment must be reported to the IT Service Desk within 24 hours.",
            ]),
            ("3. Working from Another Location", [
                "3.1 Another city in India. With manager approval, employees may work from another city in India for up to 20 working days per year. Such days are not counted as leave.",
                "3.2 Working from abroad. Working from abroad is not permitted without approval from HR and Finance, who must complete a tax and legal review. Requests must be submitted at least 45 days in advance.",
            ]),
            ("4. Information Security", [
                "4.1 Secure access. Employees must connect to the corporate VPN when accessing company systems remotely and must not use public Wi-Fi for confidential work without it.",
                "4.2 Confidential information. Printing confidential documents at home is prohibited.",
            ]),
        ],
    },
}


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "Acme Technologies India Pvt Ltd - Confidential - Internal use only")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build(filename: str, spec: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / filename
    styles = getSampleStyleSheet()
    title = ParagraphStyle("T", parent=styles["Title"], fontSize=20, spaceAfter=4)
    meta = ParagraphStyle("M", parent=styles["Normal"], fontSize=9, textColor=colors.grey, spaceAfter=14, alignment=1)
    h = ParagraphStyle("H", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("B", parent=styles["BodyText"], fontSize=10.5, leading=14.5, spaceAfter=7)
    story = [Paragraph(spec["title"], title), Paragraph(spec["meta"], meta)]
    for heading, paras in spec["sections"]:
        story.append(Paragraph(heading, h))
        story += [Paragraph(p.replace("&", "&amp;"), body) for p in paras]
    SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title=spec["title"], author="Acme Technologies HR",
    ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    return path


if __name__ == "__main__":
    for name, spec in POLICIES.items():
        print("wrote", build(name, spec))
