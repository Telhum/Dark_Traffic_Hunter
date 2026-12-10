# 🕵️ Dark Traffic Hunter — Contrainteligência de Rede em Tráfego Criptografado

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![ETA](https://img.shields.io/badge/Encrypted%20Traffic-TLS%20%7C%20HTTPS%20%7C%20VPN-10B981?style=for-the-badge)
![ML Unsupervised](https://img.shields.io/badge/Unsupervised%20ML-Isolation%20Forest%20%7C%20LOF-60A5FA?style=for-the-badge)
![Scapy](https://img.shields.io/badge/Forensics-PCAP%20%2B%20Scapy-F59E0B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> **Sistema open-source de contrainteligência de rede e *Encrypted Traffic Analysis* (ETA) que detecta Comando e Controle (*C2 Beaconing*), exfiltração silenciosa de dados e varreduras furtivas em tráfego criptografado — analisando apenas metadados comportamentais, sem quebrar criptografia.**

---

## 💡 Explicação Simples (Para Qualquer Pessoa Entender)

Hoje, mais de 95% do tráfego da Internet — inclusive a comunicação de malwares modernos e roubo de dados — trafega **criptografado** (HTTPS/TLS ou VPN). Um firewall antigo não consegue ler o conteúdo das mensagens.

**Então como equipes de Cibersegurança, SOC e Inteligência conseguem detectar um invasor escondido dentro de um túnel criptografado?**
Observando o **comportamento físico do tráfego** (como olhar envelopes lacrados passando na esteira sem abri-los):
- **Navegação humana normal:** você clica, baixa páginas grandes (muito mais download do que upload) e pausa em tempos irregulares.
- **Malware conversando com servidor invasor (*C2 Beaconing*):** funciona como um relógio robótico — envia pequenos "sinais de vida" em intervalos quase idênticos (ex.: a cada 1,5 segundo).
- **Roubo silencioso de dados (*Exfiltração*):** envia pacotes grandes no limite máximo da rede (1400–1500 bytes) de forma contínua **para fora** (muito mais upload do que download).
- **Varredura furtiva (*Stealth Scan*):** dezenas de pacotes minúsculos sem dados reais, apenas testando portas abertas.

O **Dark Traffic Hunter** mede essas assinaturas matemáticas automaticamente com **Machine Learning não-supervisionado (Isolation Forest e Local Outlier Factor)** e aponta no mapa exatamente quais conexões merecem investigação forense.

---

## 📸 Preview do Dashboard

> *(Salve os prints em `docs/images/` conforme `docs/images/README.md` para exibição automática no GitHub.)*

| Radar de Anomalias & Threat Hunting | Inspeção Forense de Fluxos & Séries Temporais |
| :---: | :---: |
| ![Radar de Anomalias](docs/images/dashboard_radar.png) | ![Inspeção Forense de Fluxos](docs/images/dashboard_forensics.png) |

---

## 1. Arquitetura do Sistema

```mermaid
flowchart LR
    subgraph Input["Coleta de Metadados (Sem Quebra de TLS)"]
        SIM["traffic_generator.py (4 perfis comportamentais + sample_flows.csv)"]
        PCAP["Upload .pcap Real (Scapy rdpcap)"]
    end

    subgraph Features["Engenharia Estatistica (src/feature_extractor.py)"]
        F1["Assimetria Upload / Download"]
        F2["IAT Mean, Std, CV e Entropia de Shannon"]
        F3["Entropia de Tamanho de Pacotes & Burstiness"]
        F4["Taxa SYN/FIN e Zero Payload"]
    end

    subgraph ML["Deteccao Nao-Supervisionada (src/anomaly_detector.py)"]
        SC["log1p + RobustScaler"]
        MOD["Isolation Forest / Local Outlier Factor"]
        CLS["Score 0-100 + Vetor de Ataque + ROC-AUC"]
        SC --> MOD --> CLS
    end

    subgraph UI["Dashboard Executivo (src/app.py)"]
        RAD["Scatter 2D (Up/Down x CV IAT) + ROC + Score Dist"]
        FOR["Inspecao Forense + Series Temporais de Pacotes/IAT"]
    end

    SIM --> Features
    PCAP --> Features
    Features --> SC
    CLS --> RAD
    CLS --> FOR
```

---

## 2. Metodologia Estatística & Guia de Defesa Técnica

Ideal para apresentar em entrevistas técnicas de **SOC / Threat Hunting, Perícia Digital (PF) e Inteligência Cibernética (ABIN)**:

1. **Coeficiente de Variação do IAT ($CV_{\text{IAT}} = \sigma_{\text{IAT}} / \mu_{\text{IAT}}$):**
   - Mede a regularidade relativa entre pacotes. Beacons de C2 exibem $CV < 0{,}12$; navegação humana log-normal apresenta $CV > 0{,}65$.
2. **Índice de Burstiness de Goh-Barabási ($B = \frac{\sigma - \mu}{\sigma + \mu} \in [-1, 1]$):**
   - $B \to -1$: sinal determinístico/periódico (C2); $B \approx 0$: processo aleatório; $B > 0$: rajadas irregulares (humanos).
3. **Entropia de Shannon (IAT e Tamanho de Pacotes):**
   - $H(X) = -\sum_{i=1}^{k} p(x_i)\log_2 p(x_i)$ sobre intervalos discretizados e faixas de tamanho de pacote.
4. **Assimetria Volumétrica (`upload_download_ratio`):**
   - Fluxos normais HTTPS têm razão $< 0{,}4$; exfiltrações sustentadas superam $5{,}0\times$ com pacotes próximos ao MTU (1400–1500 bytes).
5. **Machine Learning Não-Supervisionado (`IsolationForest` & `LocalOutlierFactor`):**
   - Não depende de assinaturas conhecidas (*zero-day friendly*). Utiliza `log1p` + `RobustScaler` para evitar que razões extremas de upload dominem o espaço vetorial.

---

## 3. Estrutura do Repositório

```text
Dark_Traffic_Hunter/
├── data/
│   └── sample_flows.csv            # Dataset realista de fluxos gerado automaticamente
├── docs/
│   └── images/
│       └── README.md               # Guia de prints exibidos no README
├── src/
│   ├── __init__.py                 # Metadados do pacote
│   ├── traffic_generator.py        # Gerador estatístico (4 perfis) + parser .pcap via Scapy
│   ├── feature_extractor.py        # Entropia IAT/Pacotes, CV, Burstiness, Assimetria Up/Down
│   ├── anomaly_detector.py         # Isolation Forest, LOF, Score 0–100, diagnóstico e ROC-AUC
│   └── app.py                      # Dashboard ultra-minimalista em Streamlit + Plotly
├── tests/
│   └── test_anomaly_detector.py    # Testes unitários com pytest
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Como Executar

### 1. Clonar e configurar o ambiente virtual

**Windows (PowerShell):**
```powershell
git clone https://github.com/Telhum/Dark_Traffic_Hunter.git
cd Dark_Traffic_Hunter
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Telhum/Dark_Traffic_Hunter.git
cd Dark_Traffic_Hunter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar o Dashboard de Threat Hunting
```bash
streamlit run src/app.py
```
Acesse em `http://localhost:8501`. Você pode simular tráfego criptografado ou fazer upload de um arquivo `.pcap` real na barra lateral.

### 3. Rodar os Testes Unitários (`pytest`)
```bash
pytest -v
```

---

## 5. Ética e Uso Responsável

O **Dark Traffic Hunter** é uma ferramenta estritamente **defensiva** de análise estatística de metadados de rede (*Blue Team / Threat Hunting*), projetada para ambientes autorizados, laboratórios de perícia digital e pesquisa acadêmica. Não realiza interceptação não autorizada nem quebra de criptografia.
