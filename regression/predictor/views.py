from django.shortcuts import render
from .forms import CustomerPredictionForm
from ml.predict import predict_customer


def home(request):
    predictions = None

    if request.method == "POST":
        form = CustomerPredictionForm(request.POST)

        if form.is_valid():
            data = {
            "Gender": form.cleaned_data["Gender"],
            "Senior Citizen": form.cleaned_data["Senior_Citizen"],
            "Partner": form.cleaned_data["Partner"],
            "Dependents": form.cleaned_data["Dependents"],
            "Tenure Months": form.cleaned_data["Tenure_Months"],
            "Phone Service": form.cleaned_data["Phone_Service"],
            "Multiple Lines": form.cleaned_data["Multiple_Lines"],
            "Internet Service": form.cleaned_data["Internet_Service"],
            "Online Security": form.cleaned_data["Online_Security"],
            "Online Backup": form.cleaned_data["Online_Backup"],
            "Device Protection": form.cleaned_data["Device_Protection"],
            "Tech Support": form.cleaned_data["Tech_Support"],
            "Streaming TV": form.cleaned_data["Streaming_TV"],
            "Streaming Movies": form.cleaned_data["Streaming_Movies"],
            "Contract": form.cleaned_data["Contract"],
            "Paperless Billing": form.cleaned_data["Paperless_Billing"],
            "Payment Method": form.cleaned_data["Payment_Method"],
            "Monthly Charges": form.cleaned_data["Monthly_Charges"],
            "Total Charges": form.cleaned_data["Total_Charges"],
            "CLTV": form.cleaned_data["CLTV"]
        }

        predictions = predict_customer(data)

    else:
        form = CustomerPredictionForm()

    return render(
        request,
        "predictor/home.html",
        {
            "form": form,
            "predictions": predictions
        }
    )