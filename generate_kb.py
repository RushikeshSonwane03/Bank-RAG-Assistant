import os
import random
from datetime import datetime, timedelta

DATA_DIR = r"d:\Jio-Institute\Academic\Quarter-04\Term-08\LLM - Dr. Sunil Kumar Vuppala\Implementations\Assignment-1\bank-rag-assistant\data\transcripts"
os.makedirs(DATA_DIR, exist_ok=True)

CATEGORIES = {
    "Home Loan": (1, 10),
    "Personal Loan": (11, 18),
    "Savings & Current Account": (19, 25),
    "Credit Card": (26, 32),
    "Fixed Deposit / RD": (33, 38),
    "KYC & Document Issues": (39, 43),
    "Internet Banking / ATM": (44, 47),
    "NRI & Remittance": (48, 50)
}

CITIES = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]
PROFILES = ["Salaried IT professional", "Self-employed businessman", "Retired senior citizen", "Student", "Freelancer", "First-time homebuyer", "Existing customer", "Doctor", "Teacher", "Engineer"]
RESOLUTIONS = ["Resolved", "Pending", "Escalated"]

CONVERSATIONS = {
    "Home Loan": [
        ("I'm looking to buy a 2BHK flat. What is the current interest rate?", "Our current home loan interest rates start at 8.5% per annum for salaried individuals. The tenure can go up to 30 years."),
        ("What documents will I need to submit?", "You'll need your last 3 months' salary slips, Form 16 for the last 2 years, 6 months' bank statements, PAN card, Aadhaar card, and property documents."),
        ("Is there any processing fee?", "Yes, there's a processing fee of 0.5% of the loan amount, which is non-refundable after the application is submitted."),
        ("Can my spouse be a co-applicant?", "Absolutely. Adding a co-applicant can even increase your eligibility by considering both incomes.")
    ],
    "Personal Loan": [
        ("I need a personal loan for a medical emergency. How fast can I get it?", "For pre-approved customers, the loan can be disbursed within 4 hours. Otherwise, it takes 24-48 hours."),
        ("What is the maximum amount I can apply for?", "Based on your income and credit score, you can apply for up to 25 Lakhs without collateral."),
        ("Can I prepay the loan after a year?", "Yes, you can prepay the loan after paying 12 EMIs, but there will be a 3% foreclosure charge on the principal outstanding."),
        ("Do I need to submit physical documents?", "No, the entire process can be completed digitally via our net banking portal using your Aadhaar XML for E-KYC.")
    ],
    "Savings & Current Account": [
        ("What is the minimum balance for a regular savings account?", "The minimum average monthly balance requirement is Rs. 10,000 for urban branches and Rs. 5,000 for semi-urban."),
        ("Are there charges if I don't maintain it?", "Yes, a penalty of Rs. 500 plus GST is levied per month for non-maintenance of the minimum balance."),
        ("How can I open a current account for my new business?", "You'll need your business registration proof, GST certificate, board resolution if it's a company, and personal KYC of authorized signatories."),
        ("Can I get a chequebook immediately?", "We can issue an instant welcome kit with a non-personalized chequebook at the branch. A personalized one will be mailed in 5 working days.")
    ],
    "Credit Card": [
        ("I want to apply for a travel credit card.", "We have the MilesPlus card which offers great rewards on flight bookings, 4 lounge access per quarter, and zero forex fee options."),
        ("What is the annual fee for this card?", "The annual fee is Rs. 2,999 plus GST, but it is entirely waived if your annual spend exceeds Rs. 3 Lakhs in the previous year."),
        ("Does it have international markup fees?", "The foreign currency markup is 2% on this card, which is significantly lower than our standard 3.5% markup."),
        ("How do I redeem my reward points?", "Points can be redeemed via our mobile app catalog for flights, hotel stays, brand vouchers, or even as statement credit (cashback).")
    ],
    "Fixed Deposit / RD": [
        ("What is the interest rate for a 1-year FD?", "For a 1-year tenure, the rate is 7.10% per annum for general citizens and 7.60% for senior citizens."),
        ("Can I break the FD if I need money urgently?", "Yes, premature withdrawal is allowed, but the interest rate applicable will be reduced by 1% as a penalty from the rate applicable for the holding period."),
        ("Is the interest taxable?", "Yes, TDS is deducted at 10% if the annual interest exceeds Rs. 40,000 (Rs. 50,000 for seniors). You can submit Form 15G/15H to prevent this if your total income is below the taxable limit."),
        ("Can I open a Recurring Deposit for my child?", "Yes, you can open a minor RD account under your legal guardianship. The standard interest rates for the respective tenures will apply.")
    ],
    "KYC & Document Issues": [
        ("My account is frozen for KYC pending. What should I do?", "You need to submit your latest Aadhaar and PAN card copies to your home branch to update your Re-KYC records."),
        ("Can I do video KYC instead of visiting the branch?", "Yes, if you have your original physical PAN card handy and good internet, you can Complete Video KYC via the link sent to your registered email."),
        ("How long does it take to unfreeze the account after KYC submission?", "Once the documents are verified, the account will be un-frozen within 24 to 48 working hours depending on system sync."),
        ("I recently changed my address. Do I need to submit new KYC?", "Yes, please submit a utility bill, passport, or updated Aadhaar card as proof of your new address along with the filled address change request form.")
    ],
    "Internet Banking / ATM": [
        ("I forgot my internet banking password and my account is locked.", "You can reset your password online using the 'Forgot Password' link, provided you have your active debit card and its ATM PIN."),
        ("I don't have my debit card with me right now. Can I visit a branch?", "Yes, you can visit the nearest branch with your ID proof and they will issue a physical PIN mailer, which will be delivered to your registered address in 7 days."),
        ("An ATM deducted money but didn't dispense cash. What should I do?", "I apologize for the inconvenience. As per RBI guidelines, the money will automatically reverse to your account within 5 working days."),
        ("What if it doesn't reverse in 5 days?", "Please raise a formal complaint via our mobile app under 'Card Services' or right now on this call, and we will initiate a chargeback which takes up to 7 more days.")
    ],
    "NRI & Remittance": [
        ("I just moved to Dubai. How can I convert my savings account to NRO?", "You need to submit the account conversion form along with your visa copy, employment letter, passport copies, and foreign address proof."),
        ("What is the exact difference between NRE and NRO accounts?", "NRE is for parking your foreign earnings with full repatriability and tax-free interest in India. NRO is for income earned in India like rent, and the interest is fully taxable."),
        ("Can I transfer money from my NRO to my NRE account?", "Transfers from NRO to NRE require a CA certificate (Form 15CB) and a self-declaration (Form 15CA) to ensure taxes have been paid on the Indian funds before repatriation."),
        ("How long does an inward SWIFT remittance take to reflect in my NRE account?", "Usually, SWIFT transfers take 2 to 4 working days to reflect in your account depending on the correspondent banks involved in routing the funds.")
    ]
}

def generate_text():
    start_date = datetime(2023, 1, 1)
    
    for cat, (start_idx, end_idx) in CATEGORIES.items():
        for i in range(start_idx, end_idx + 1):
            file_id = f"call_{i:03d}"
            date_str = (start_date + timedelta(days=random.randint(0, 450))).strftime("%Y-%m-%d")
            age = random.randint(22, 65)
            profile = f"{random.choice(PROFILES)}, age {age}, {random.choice(CITIES)}"
            resolution = random.choice(RESOLUTIONS)
            
            content = f"TRANSCRIPT_ID: {file_id}\n"
            content += f"DATE: {date_str}\n"
            content += f"CATEGORY: {cat}\n"
            content += f"CUSTOMER_PROFILE: {profile}\n"
            content += f"RESOLUTION: {resolution}\n"
            content += "---\n"
            
            # dialogue turns
            dialogues = CONVERSATIONS[cat]
            for c_line, e_line in dialogues:
                content += f"Customer: {c_line}\n\n"
                content += f"Executive: {e_line}\n\n"
            
            content += "---\n"
            content += f"EXECUTIVE_NOTES: Addressed customer query regarding {cat}. Resolution status is {resolution}. Advised them on standard bank procedures and documented the call for future reference.\n"
            
            file_path = os.path.join(DATA_DIR, f"{file_id}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
                
if __name__ == "__main__":
    generate_text()
    print("✅ All 50 transcripts generated.")
