# Dark Traffic Hunter

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![ETA](https://img.shields.io/badge/Domain-Encrypted%20Traffic%20Analysis-10B981?style=flat-square)
![ML](https://img.shields.io/badge/Models-Isolation%20Forest%20%7C%20LOF-60A5FA?style=flat-square)
![Scapy](https://img.shields.io/badge/Forensics-PCAP%20%2B%20Scapy-F59E0B?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-7%20passed-10B981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

Detecção não-supervisionada de anomalias comportamentais em tráfego de rede criptografado (TLS/HTTPS/VPN), identificando *C2 Beaconing*, exfiltração silenciosa de dados e varreduras furtivas a partir de metadados de pacotes — sem inspeção ou quebra de criptografia.

## Motivação

Com a adoção generalizada de TLS 1.3 e túneis VPN, inspeção profunda de payload (DPI) deixa de ser viável na maior parte do tráfego. Construí o **Dark Traffic Hunter** para validar na prática técnicas de *Encrypted Traffic Analysis* (ETA): extrair apenas assinaturas temporais e volumétricas de fluxos (inclusive a partir de arquivos `.pcap` reais via `Scapy`) e testar se modelos não-supervisionados conseguem isolar canais de Comando e Controle e exfiltração sem depender de assinaturas prévias.

## Preview do Dashboard

> Prints opcionais podem ser adicionados em `docs/images/` conforme `docs/images/README.md`.

| Radar de Anomalias e Mapa Comportamental 2D | Inspeção Forense e Séries Temporais |
| :---: | :---: |
| ![Radar de Anomalias](docs/images/dashboard_radar.png) | ![Inspeção Forense de Fluxos](docs/images/dashboard_forensics.png) |

## Principais Achados Experimentais

Na execução sobre o dataset de referência (`data/sample_flows.csv`, 240 fluxos: 75% navegação normal, 10% C2 beaconing, 10% exfiltração, 5% stealth scan) com contaminação configurada em `25%`:

- **Separação dos clusters comportamentais (médias observadas por classe):**
  - `normal_browsing`: `CV IAT = 1.162`, razão `Upload/Download = 0.067x`, `Burstiness = +0.060`.
  - `c2_beaconing`: `CV IAT = 0.030`, razão `Upload/Download = 1.253x`, `Burstiness = -0.942` (periodicidade quase determinística).
  - `data_exfiltration`: `CV IAT = 0.567`, razão `Upload/Download = 128.57x`, `Burstiness = -0.278` (upload contínuo próximo ao MTU).
  - `stealth_scan`: `CV IAT = 0.894`, razão `Upload/Download = 2.233x`, com alta densidade de flags `SYN/FIN/RST` e pacotes `< 68 bytes`.
- **Desempenho dos modelos não-supervisionados:**
  - **Isolation Forest:** `ROC-AUC = 0.996`, `F1-Score = 0.950`, `Precision = 0.950`, `Recall = 0.950`, `FPR = 1,67%`.
  - **Local Outlier Factor (LOF):** com `n_neighbors` fixo pequeno (`k = 20`), clusters densos de C2/exfiltração mascaram a própria anomalia (`AUC = 0.357`). Ao calibrar `n_neighbors` adaptativamente acima da massa esperada de contaminação, o LOF atingiu `ROC-AUC = 1.000`, `F1-Score = 1.000` e `FPR = 0,0%`.

## Arquitetura

```mermaid
flowchart LR
    subgraph Entrada["Fonte de Metadados"]
        SIM["src/traffic_generator.py (Gerador 4 perfis / sample_flows.csv)"]
        PCAP["Upload .pcap Real (Scapy rdpcap)"]
    end

    subgraph Features["Extracao (src/feature_extractor.py)"]
        FE["Upload/Download, IAT Mean/Std/CV, Entropia IAT/Pkt, Burstiness, SYN/FIN"]
    end

    subgraph ML["Deteccao (src/anomaly_detector.py)"]
        PRE["log1p + RobustScaler"]
        MOD["Isolation Forest / LOF -> Score 0-100 + Vetor de Ameaça"]
        PRE --> MOD
    end

    subgraph UI["Interface (src/app.py)"]
        DASH["Scatter 2D (Up/Down x CV IAT), ROC, Tabela e Series Temporais"]
    end

    SIM --> FE
    PCAP --> FE
    FE --> PRE
    MOD --> DASH
```

## Metodologia Estatística

- **Assimetria Volumétrica:** $\text{Ratio} = (\text{bytes\_sent} + 1) / (\text{bytes\_recv} + 1)$, isolando exfiltrações sustentadas de saída.
- **Coeficiente de Variação do IAT:** $CV_{\text{IAT}} = \sigma_{\text{IAT}} / \mu_{\text{IAT}}$, onde valores próximos de zero revelam beacons periódicos.
- **Índice de Burstiness (Goh-Barabási):** $B = (\sigma - \mu) / (\sigma + \mu) \in [-1, 1]$, distinguindo processos periódicos ($B \to -1$) de rajadas irregulares humanas ($B > 0$).
- **Entropia de Shannon:** aplicada separadamente sobre histogramas discretizados de IAT e de tamanhos de pacote.
- **Pré-processamento:** transformação `log1p` nas variáveis positivas de cauda pesada (`upload_download_ratio`, `iat_mean_ms`, `iat_std_ms`) seguida de `RobustScaler` antes do ajuste do `IsolationForest` ou `LocalOutlierFactor`.

## Estrutura do Repositório

```text
Dark_Traffic_Hunter/
├── data/
│   └── sample_flows.csv
├── docs/
│   └── images/
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── traffic_generator.py
│   ├── feature_extractor.py
│   ├── anomaly_detector.py
│   └── app.py
├── tests/
│   └── test_anomaly_detector.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Execução

```bash
git clone https://github.com/Telhum/Dark_Traffic_Hunter.git
cd Dark_Traffic_Hunter
python -m venv .venv
```

Ative o ambiente virtual e instale as dependências:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Execute o dashboard ou os testes:

```bash
streamlit run src/app.py
pytest -v
```

## Escopo e Ética

Ferramenta estritamente defensiva voltada à análise estatística de metadados de rede em ambientes autorizados e estudos forenses. Não executa interceptação ativa nem decriptação de tráfego.
