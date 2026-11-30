from django import forms


class SimulacaoDAVForm(forms.Form):
    fc = forms.FloatField(label="Heart rate (bpm)", initial=80)
    hrv = forms.FloatField(label="HRV / RMSSD (ms)", initial=35)
    spo2 = forms.FloatField(label="SpO₂ (%)", initial=97)
    temperatura = forms.FloatField(label="Body temperature (°C)", initial=36.7)
    atividade = forms.FloatField(label="Physical activity level", initial=0.3)

    pam_basal = forms.FloatField(label="Baseline MAP (mmHg)", initial=85)
    resistencia = forms.FloatField(
        label="Simplified R_eff",
        initial=18
    )

    tau_base = forms.FloatField(
        label="Lumped vascular time constant (s)",
        initial=0.8,
        min_value=0.05
    )

    vazao_basal = forms.FloatField(label="Baseline flow Q (L/min)", initial=5)
    rpm_inicial = forms.FloatField(label="Initial pump speed (RPM)", initial=5200)
    kp = forms.FloatField(label="Proportional gain Kp", initial=20)

    duracao = forms.IntegerField(label="Simulation duration (s)", initial=60)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        for field in self.fields.values():
            field.widget.attrs.update({"class": "form-control"})

class SintoniaHemodinamicaForm(forms.Form):
    abp = forms.CharField(
        label="ABP signal",
        widget=forms.Textarea(
            attrs={
                "class": "form-control",
                "rows": 8,
                "placeholder": "Paste ABP values separated by commas, spaces, or line breaks. E.g.: 82, 85, 90, 96..."
            }
        )
    )

    vazao_q = forms.FloatField(
        label="Assumed/measured Q_base (L/min)",
        initial=5,
        widget=forms.NumberInput(attrs={"class": "form-control"})
    )

from .models import MIMICRecord


class MIMICRecordUploadForm(forms.ModelForm):

    class Meta:
        model = MIMICRecord

        fields = [
            "nome",
            "record_id",
            "arquivo_zip",
            "frequencia_amostragem",            
        ]

        labels = {
            "nome": "Name",
            "record_id": "Record ID",
            "arquivo_zip": "ZIP file",
            "frequencia_amostragem": "Sampling frequency (Hz)",
        }

        widgets = {
            "nome": forms.TextInput(attrs={"class": "form-control"}),
            "record_id": forms.TextInput(attrs={"class": "form-control"}),
            "arquivo_zip": forms.ClearableFileInput(attrs={"class": "form-control"}),
            "frequencia_amostragem": forms.NumberInput(attrs={"class": "form-control"}),
            "observacoes": forms.Textarea(attrs={"class": "form-control", "rows": 3}),
        }

