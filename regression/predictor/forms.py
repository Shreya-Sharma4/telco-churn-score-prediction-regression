from django import forms


class CustomerPredictionForm(forms.Form):

    # Customer Information
    Gender = forms.ChoiceField(
        choices=[("Male", "Male"), ("Female", "Female")]
    )

    Senior_Citizen = forms.ChoiceField(
        choices=[("Yes", "Yes"), ("No", "No")],
        label="Senior Citizen"
    )

    Partner = forms.ChoiceField(
        choices=[("Yes", "Yes"), ("No", "No")]
    )

    Dependents = forms.ChoiceField(
        choices=[("Yes", "Yes"), ("No", "No")]
    )

    # Services
    Phone_Service = forms.ChoiceField(
        choices=[("Yes", "Yes"), ("No", "No")],
        label="Phone Service"
    )

    Multiple_Lines = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No phone service", "No phone service")
        ],
        label="Multiple Lines"
    )

    Internet_Service = forms.ChoiceField(
        choices=[
            ("DSL", "DSL"),
            ("Fiber optic", "Fiber optic"),
            ("No", "No")
        ],
        label="Internet Service"
    )

    Online_Security = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Online Security"
    )

    Online_Backup = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Online Backup"
    )

    Device_Protection = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Device Protection"
    )

    Tech_Support = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Tech Support"
    )

    Streaming_TV = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Streaming TV"
    )

    Streaming_Movies = forms.ChoiceField(
        choices=[
            ("Yes", "Yes"),
            ("No", "No"),
            ("No internet service", "No internet service")
        ],
        label="Streaming Movies"
    )

    # Account Information
    Contract = forms.ChoiceField(
        choices=[
            ("Month-to-month", "Month-to-month"),
            ("One year", "One year"),
            ("Two year", "Two year")
        ]
    )

    Paperless_Billing = forms.ChoiceField(
        choices=[("Yes", "Yes"), ("No", "No")],
        label="Paperless Billing"
    )

    Payment_Method = forms.ChoiceField(
        choices=[
            ("Electronic check", "Electronic check"),
            ("Mailed check", "Mailed check"),
            ("Bank transfer (automatic)", "Bank transfer (automatic)"),
            ("Credit card (automatic)", "Credit card (automatic)")
        ],
        label="Payment Method"
    )

    # Numerical Information
    Tenure_Months = forms.IntegerField(
        min_value=0,
        label="Tenure Months"
    )

    Monthly_Charges = forms.FloatField(
        min_value=0,
        label="Monthly Charges"
    )

    Total_Charges = forms.FloatField(
        min_value=0,
        label="Total Charges"
    )

    CLTV = forms.IntegerField(
        min_value=0,
        label="Customer Lifetime Value (CLTV)"
    )