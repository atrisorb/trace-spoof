# TRACE-Spoof 3.0 — Piano completo di consolidamento scientifico, espansione sperimentale, validazione indipendente e pubblicazione

**Versione del piano** 1.0<br>
**Data** 21 dicembre 2026<br>
**Repository** `F:\Progetti\trace-spoof`<br>
**Baseline Git** `fca67022fda0083e9bcba25f88d0de85ed2a6e2d`<br>
**Budget economico** 0 €, escluso il funzionamento del PC<br>
**Budget computazionale aggiuntivo** 336 ore attive, equivalenti a 14 giorni continuativi<br>
**Destinatario operativo** LLM incaricato dell'implementazione, con accesso al repository, a PowerShell, a VoiceStudio e all'hardware locale.

---

# PARTE I — Audit dello stato attuale

## 1. Obiettivo generale

Portare TRACE-Spoof al massimo livello scientifico, sperimentale e ingegneristico ragionevolmente raggiungibile con gli strumenti disponibili, producendo un benchmark difensivo di rilevamento delle voci sintetiche che sia:

- scientificamente rigoroso;
- statisticamente verificabile;
- riproducibile anche da un ricercatore esterno;
- multilingue;
- esteso a diversi generatori e detector;
- rappresentativo delle degradazioni audio reali;
- documentato sotto il profilo delle autorizzazioni;
- utilizzabile come toolkit indipendente;
- accompagnato da dati pubblicabili, documentazione e risultati verificabili;
- pronto per una pubblicazione scientifica sottoposta a peer review.

La versione 3.0 dovrà conservare integralmente le versioni precedenti, correggerne le eventuali interpretazioni errate e produrre nuove evidenze prospettiche.

**La priorità assoluta sarà la validità dei risultati.** Un esperimento che smentisce il risultato precedente rappresenta un successo scientifico se è stato eseguito correttamente.

---

## 2. Cosa è stato effettivamente realizzato

Ho esaminato il repository, il codice delle pipeline, il database DuckDB, i manifest, i risultati Parquet, le configurazioni locali dei modelli, gli hash dei file audio e la documentazione delle fonti esterne.

I riferimenti principali sono il [piano v2](PLAN_V2.md), il [protocollo preregistrato](docs/preregistration_protocol_v2.md) e la [dataset card](docs/DATASET_CARD.md).

### 2.1 Inventario verificato

| Coorte | Funzione | Master audio | Trial audio | Punteggi |
|---|---|---:|---:|---:|
| D0 | Esperimento storico | 3.500 | 24.500 | 98.000 |
| D1 | Calibrazione | 600 | 4.200 | 16.800 |
| D2 | Conferma prospettica | 2.394 | 16.758 | 67.032 |
| D3 | Secondo generatore | 640 | 4.480 | 17.920 |
| D4 | Corpus esterno | 994 | 4.970 | 19.880 |
| **Totale** | | **8.128** | **54.908** | **219.632** |

La distinzione è importante. Le 219.632 osservazioni riportate nel messaggio sono punteggi prodotti dai detector. I trial audio registrati sono 54.908 e comprendono trasformazioni e ripetizioni di master correlati.

Il numero di osservazioni statisticamente indipendenti è ulteriormente inferiore e dipende dal contrasto analizzato.

### 2.2 Componenti già presenti e da preservare

- Quattro detector operativi.
- Generazione mediante OmniVoice e Supertonic-3.
- Sette condizioni acustiche controllate.
- Valutazione inglese e italiana.
- Generazione a 8, 16 e 32 diffusion steps.
- Controlli ASR mediante faster-whisper.
- Analisi spettrale.
- Analisi ECAPA-TDNN.
- Bootstrap gerarchico.
- Correzione Holm-Bonferroni.
- Analisi di calibrazione.
- Verifica FP16 contro FP32 su 280 file per ciascun detector SSL.
- Gestione delle interruzioni e dei checkpoint.
- Preregistrazione interna di D2.
- Ventidue tabelle e diciotto figure.
- Rapporto scientifico inglese di 25 pagine.
- Sintesi italiana di 5 pagine.
- Supplemento tecnico di 21 pagine.
- Pacchetti locali di distribuzione.
- Suite storica di test automatici.

Queste componenti costituiscono una base consistente per la versione 3.0.

---

## 3. Problemi scoperti durante l'audit

Ho trovato criticità più importanti dei limiti elencati nel messaggio ricevuto. Alcune incidono direttamente sull'interpretazione scientifica dei risultati.

### 3.1 Criticità P0 — Sovrapposizione tra D4 e le coorti precedenti

La documentazione dichiara che i parlanti autentici di D4 sono disgiunti da D1 e D2.

Ho verificato direttamente i file WAV presenti sul disco e ricalcolato gli hash SHA-256.

Il risultato è il seguente.

| Sovrapposizione | Parlanti condivisi | Registrazioni identiche |
|---|---:|---:|
| D4 con D1 | 1 | 12 |
| D4 con D2 | 6 | 60 |
| **Totale** | **7 su 14** | **72 su 497** |

Dei 497 autentici D4, **233 appartengono a parlanti già presenti in D1 o D2**.

La causa individuata è nel codice di acquisizione D4. Il filtro tenta di leggere i campi `source_speaker_id` e `wav_sha256`, mentre il manifest precedente contiene `original_key_hash` e `audio_sha256`.

Di conseguenza, le liste di esclusione risultano inefficaci.

Riferimento diretto al [codice di acquisizione D4](src/tracespoof/research/p18_d4_external.py#L508).

#### Conseguenze

- La generalizzazione esterna di D4 deve essere rivalutata.
- Una parte degli autentici è stata utilizzata anche nella calibrazione.
- Il risultato di WavLM rimane valido come misura descrittiva sul campione effettivamente utilizzato.
- La dichiarazione di completa indipendenza tra coorti è errata.
- L'entità e la direzione dell'eventuale distorsione devono essere misurate.

Questa è la prima problematica da risolvere.

### 3.2 Criticità P0 — La durata distingue le classi di D4

Ho calcolato la distribuzione delle durate direttamente sui master D4.

| Caratteristica | Autentici | Sintetici |
|---|---:|---:|
| Durata minima | 10,00 s | 1,536 s |
| Durata mediana | 12,64 s | 6,954 s |
| Durata media | 12,497 s | 7,168 s |
| Durata massima | 15,00 s | 19,28 s |
| Audio inferiori a 4,0375 s | 0 | 88 |

Utilizzando esclusivamente la durata come punteggio di classificazione, senza analizzare il contenuto audio, si ottiene:

**ROC-AUC = 0,9299.**

È un confondente estremamente forte.

Questo non dimostra che i detector stiano effettivamente sfruttando la durata. Dimostra che il dataset consente una discriminazione elevata attraverso una caratteristica estranea alla sintesi vocale.

Anche D2 presenta differenze di durata da approfondire.

| Categoria D2 | Durata mediana EN | Durata mediana IT |
|---|---:|---:|
| Autentici | 11,91 s | 11,995 s |
| Designed | 8,067 s | 9,494 s |

Di conseguenza sarà necessario ripetere le valutazioni impiegando finestre uniformi, campioni abbinati e controlli specifici.

### 3.3 Criticità P0 — Identificazione imprecisa dei detector

Le configurazioni effettivamente presenti nella cache locale mostrano discrepanze rispetto alla descrizione delle architetture nel paper.

| Nome utilizzato | Configurazione effettivamente osservata |
|---|---|
| SSL-AASIST XLS-R | `Wav2Vec2ForSequenceClassification`, 24 layer, hidden size 1024 |
| WavLM-Forensic Large | `WavLMForSequenceClassification`, 12 layer, hidden size 768, derivato da `microsoft/wavLM-base` |

Il modello Gustking viene caricato mediante `AutoModelForAudioClassification`. Non è stata identificata nel wrapper una testa AASIST corrispondente all'architettura dichiarata.

La [model card Gustking](https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification) e la [model card DavidCombei](https://huggingface.co/DavidCombei/wavLM-base-Deepfake_V2) richiedono quindi una descrizione più prudente.

In particolare, DavidCombei indica un dataset di fine-tuning sconosciuto. Le attribuzioni relative al training multicorpus e all'indipendenza da MLAAD devono essere ricontrollate.

#### Azione richiesta

Preservare gli identificatori storici per compatibilità e assegnare alle architetture nomi scientificamente corretti.

Integrare inoltre un autentico SSL-AASIST come detector aggiuntivo, se eseguibile sul PC.

### 3.4 Criticità P0 — Le ripetizioni OmniVoice sono tutte identiche

Ho confrontato direttamente i file audio delle 114 ripetizioni di D1 e D2.

| Coorte | Ripetizioni | Identiche byte per byte |
|---|---:|---:|
| D1 | 24 | 24 |
| D2 | 90 | 90 |
| **Totale** | **114** | **114** |

Questa verifica conferma la ripetibilità nelle condizioni utilizzate.

Rimane da misurare la variabilità tra generazioni realmente indipendenti.

L'interfaccia MCP attuale di VoiceStudio espone il parametro `steps`, mentre non espone direttamente un parametro `seed` per `generate_speech`. Sarà necessario verificare il backend nativo, la gestione dei profili e l'eventuale caching.

### 3.5 Criticità P0 — Incoerenze nei verdetti statistici

Il codice P16 utilizza `expected_sign=0` durante la classificazione dei risultati.

Questo impedisce alla funzione di riconoscere automaticamente gli effetti statisticamente significativi di segno contrario alle ipotesi direzionali.

Per esempio:

- H3 di RawNet2 produce un'interazione negativa di −21,24 pp e viene salvata come `CONFIRMED`.
- H4 di WavLM contro RawNet2 produce differenze positive di circa 20 pp e viene salvata come `CONFIRMED`.

Il testo del rapporto interpreta correttamente alcuni di questi risultati come contrari all'ipotesi iniziale, ma il dato strutturato rimane incoerente.

Occorrerà separare formalmente:

1. significatività statistica;
2. direzione dell'effetto;
3. rilevanza pratica;
4. equivalenza;
5. conferma dell'ipotesi formulata.

### 3.6 Criticità P0 — Licenza effettiva di OmniVoice

Il registro dei diritti utilizza Apache-2.0 per OmniVoice.

La [model card della revisione presente nella cache locale](https://huggingface.co/k2-fsa/OmniVoice/blob/c5fdb5ccb189668d56333f77ba2629f4cd7535f4/README.md) distingue invece il codice Apache-2.0 dai pesi preaddestrati soggetti a condizioni CC-BY-NC.

Questo richiede una nuova verifica dei diritti applicabili a:

- utilizzo dei pesi;
- generazione di audio;
- distribuzione degli output;
- dataset derivati;
- licenza assegnata al pacchetto Open.

Non si deve dedurre automaticamente che gli output ereditino la licenza dei pesi. Nemmeno la loro distribuibilità sotto CC BY può essere data per acquisita.

La pubblicazione dei pacchetti audio dovrà attendere la risoluzione di questa discrepanza.

### 3.7 Criticità P1 — Background non perfettamente abbinati tra D2 e D3

D3 riutilizza 320 prompt D2 e i corrispondenti autentici.

Ho verificato che soltanto **23 dei 320 gruppi** utilizzano la medesima traccia di background tra i sintetici D3 e gli autentici D2.

I restanti 297 gruppi utilizzano tracce differenti.

La causa è la selezione indipendente del background all'interno delle due pipeline.

Questo introduce una potenziale distorsione nei confronti degradati tra generatori.

### 3.8 Criticità P1 — Conformità P.56 da dimostrare

La funzione DSP utilizza una stima dell'attività vocale basata su finestre da 20 ms e una soglia relativa alla potenza massima.

Si tratta di un'approssimazione ispirata alla P.56.

Il controllo di conformità storico deriva dall'errore del medesimo metodo impiegato nella generazione del mixing.

La piena conformità dovrà essere verificata rispetto alla [raccomandazione ITU-T P.56](https://www.itu.int/rec/T-REC-P.56/en) e a una seconda implementazione indipendente.

### 3.9 Criticità P1 — Campione e potenza statistica

Il piano precedente prevedeva originariamente 80 nuovi parlanti.

P13 aveva individuato configurazioni candidate fino a 128 parlanti. P14 ha effettivamente selezionato 60 parlanti, suddivisi in:

- 12 per D1;
- 48 per D2.

Le simulazioni storiche di potenza utilizzano proxy derivati dai margini dei punteggi e test sulle medie per parlante.

Queste simulazioni sono utili per una prima pianificazione, ma non dimostrano la potenza effettiva della procedura completa basata su ROCCH-EER, minDCF, bootstrap gerarchico e correzione multipla.

È necessario eseguire una simulazione aderente agli stimatori finali.

### 3.10 Criticità P1 — Genere dedotto dalla frequenza fondamentale

Il codice P14 classifica deterministicamente i parlanti attraverso una soglia F0 di 165 Hz.

Questa operazione produce una categorizzazione acustica approssimativa.

Non consente di dichiarare che il genere dei parlanti sia stato verificato.

Nella versione 3.0 bisognerà distinguere:

- metadati dichiarati dal corpus;
- caratteristiche acustiche misurate;
- caratteristiche impostate nei profili sintetici;
- informazioni sconosciute.

### 3.11 Criticità P1 — Riproducibilità ancora parziale

| Livello | Stato effettivo |
|---|---|
| R1 | 104 celle ricomputate da punteggi locali, con confronto sui valori arrotondati |
| R2 | 8 file C0 per AASIST e RawNet2 |
| R3 | Criteri di replica definiti, nuova replica completa ancora da eseguire |
| R4 | Documentazione e modulo discrepanze predisposti |
| Replica esterna | Assente |

La coincidenza numerica pari a zero di R1 riguarda le precisioni di arrotondamento utilizzate nei confronti.

Inoltre, il pacchetto Reproducible contiene alcuni score privi delle informazioni necessarie per ricostruire autonomamente tutti i join. Per esempio, il file degli score D0 non contiene direttamente etichetta e condizione.

Una verifica completa dovrà partire da un ambiente pulito e dai soli materiali effettivamente distribuibili.

### 3.12 Criticità P1 — Tracciamento incompleto

Nel database locale risultano:

- 11 esecuzioni ancora marcate `RUNNING`;
- zero righe nella tabella `channel_transforms`;
- zero righe nella tabella `detector_runs`;
- zero righe nella tabella `release_assets`.

Le informazioni sono in parte presenti nei file Parquet e JSON.

Il database non rappresenta ancora una fonte completa della provenienza sperimentale.

Anche la rendicontazione temporale deve essere corretta. Ho ricavato circa **54,48 ore registrate** attraverso l'unione degli intervalli disponibili, mentre la tabella pubblicata arriva a circa 21,05 ore per G8–G19, sommando le esecuzioni finali riportate.

I due valori rappresentano misure differenti. Nessuno dei due va utilizzato automaticamente come costo completo senza ricostruire retry, fallimenti e interruzioni.

---

## 4. Matrice generale delle attività mancanti

| Area | Stato attuale | Obiettivo v3 | Priorità |
|---|---|---|---|
| Integrità D4 | Sovrapposizioni verificate | Nuova coorte disgiunta | P0 |
| Confondenti D4 | Durata fortemente predittiva | Controllo e abbinamento | P0 |
| Identificazione detector | Descrizioni incoerenti | Architetture certificate | P0 |
| Licenze dei modelli | Discrepanze | Registro verificato | P0 |
| H2 prospettica | Assente | Esperimento autorizzato | P0 |
| Verdetti statistici | Incoerenti | Classificazione formale | P0 |
| Associazione background | Parziale | Abbinamento completo | P0 |
| Potenza | Approssimata | Simulazione fedele | P1 |
| Italiano esterno | Assente | Corpus esterno IT | P1 |
| Variabilità sintesi | Parziale | Seed indipendenti | P1 |
| Codec neurali | Assenti | EnCodec e alternative | P1 |
| Telefonia | Assente | AMR, G.711, G.722 | P1 |
| Riverbero | Assente | RIR misurate e simulate | P1 |
| Trasmissione reale | Assente | Acquisizioni controllate | P2 |
| Nuovi generatori | Due motori | Almeno tre, obiettivo quattro | P1 |
| Nuovi detector | Quattro | Almeno sei, obiettivo otto | P1 |
| Calibrazione | Parziale | Multidominio e prior realistici | P1 |
| Fusione | Media uniforme | Fusione appresa e validata | P2 |
| RQ6–RQ8 | Prevalentemente storiche | Estensione alle nuove coorti | P1 |
| Valutazione umana | Foglio predisposto | Ascolto realmente eseguito | P2 |
| Replica R3 | Pianificata | Nuovi soggetti e prompt | P1 |
| Replica indipendente | Assente | Esecuzione documentata da terzi | P1 |
| Dataset Open | 24 WAV sintetici | Corpus bilanciato autorizzato | P1 |
| Toolkit | Versione 0.1.0 | Versione stabile 1.0.0 | P1 |
| Pubblicazione | Report locale e Git | Deposito versionato e DOI | P1 |
| Peer review | Assente | Sottomissione scientifica | P1 |

---

# PARTE II — Soluzione al problema delle licenze e dei consensi

## 5. Perché non sono state utilizzate voci con licenza?

Le voci con licenza erano già state utilizzate.

D1 e D2 provengono da [Multilingual LibriSpeech, OpenSLR 94](https://www.openslr.org/94/), distribuito con licenza CC BY 4.0.

Il problema è che la licenza sul file audio e l'autorizzazione a replicare l'identità vocale rappresentano questioni differenti.

La [CC BY 4.0, sezione 2(b)](https://creativecommons.org/licenses/by/4.0/legalcode.en) distingue i diritti concessi dalla licenza dai diritti relativi alla personalità e alla riservatezza.

Anche il [Regolamento europeo 2016/679](https://eur-lex.europa.eu/legal-content/IT/TXT/?uri=CELEX%3A32016R0679) richiede di valutare il trattamento dei dati personali e, quando applicabile, quello dei dati biometrici destinati all'identificazione univoca.

Non ogni registrazione vocale costituisce automaticamente un dato biometrico appartenente a una categoria particolare. La valutazione dipende anche dalle finalità e dalle operazioni effettuate.

TRACE-Spoof v2 aveva adottato una regola progettuale prudenziale che richiedeva `EXPLICIT_CONSENT` per nuovi cloni.

La questione principale è che il codice di P14, P15 e P16 è stato sviluppato direttamente intorno allo **Scenario B**, con la generazione di nuovi cloni disabilitata.

Non risulta implementata una procedura completa di acquisizione di dataset alternativi con autorizzazione esplicita, né un percorso prospettico funzionante per lo Scenario A.

Questo è uno dei compiti centrali della versione 3.0.

---

## 6. Fonte prioritaria individuata — Kyutai Unmute Voice Donation

È stata individuata una fonte particolarmente promettente.

### 6.1 Dataset candidato

[Kyutai TTS Voices](https://huggingface.co/kyutai/tts-voices) contiene una sezione denominata [voice-donations](https://huggingface.co/kyutai/tts-voices/tree/main/voice-donations).

La documentazione ufficiale dichiara:

- 228 voci di volontari che hanno superato la verifica;
- distribuzione CC0 della sezione delle donazioni;
- progetto di donazione specificamente destinato alla ricerca e allo sviluppo delle tecnologie vocali.

I [termini della donazione](https://kyutai.org/next/legal/Terms%20of%20Use%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf) contemplano espressamente la trasformazione dei campioni, lo sviluppo di tecnologie TTS e la ricerca sulla replica delle voci.

La [privacy policy](https://kyutai.org/legal/Privacy%20Policy%20-%20Unmute%20Voice%20Donation%20Project%20v1.pdf) esplicita la possibilità che terzi replichino una voce e contempla la rimozione dei contributi.

**È il primo dataset da verificare per H2.**

L'idoneità definitiva dipenderà dalla verifica puntuale dell'autorizzazione al riutilizzo da parte di terzi, delle condizioni applicabili, delle eventuali revoche e della copertura linguistica.

### 6.2 Procedura obbligatoria di ammissione

L'implementatore dovrà:

1. Recuperare la revisione corrente del repository ufficiale.
2. Identificare esclusivamente il sottoinsieme `voice-donations`.
3. Acquisire le versioni applicabili dei termini, della privacy policy e dell'Acceptable Use Policy.
4. Registrare URL, revisione, data e SHA-256 delle evidenze.
5. Verificare che il consenso documentato copra la replica vocale effettuata da terzi per la ricerca proposta.
6. Verificare che i contributi risultino ancora disponibili nell'elenco ufficiale.
7. Verificare le condizioni di conservazione, elaborazione e revoca.
8. Distinguere le registrazioni originali dalle versioni migliorate.
9. Contare ciascun donatore una sola volta.
10. Determinare la lingua effettivamente pronunciata.
11. Verificare che sia presente un unico parlante.
12. Misurare durata, qualità, clipping, rumore e attività vocale.
13. Preferire campioni originali tra 5 e 20 secondi compatibili con il backend locale.
14. Rifiutare i campioni con diritti o provenienza non dimostrabili.

Non utilizzare automaticamente le altre cartelle del repository Kyutai, che provengono da fonti differenti.

Non utilizzare le versioni `enhanced` come soggetti indipendenti.

### 6.3 Ricerca di fonti alternative

Se Kyutai non è sufficiente:

- cercare ulteriori dataset di donazione vocale;
- cercare raccolte accademiche con consenso specifico alla replica;
- verificare dataset TTS accompagnati da liberatorie pubbliche applicabili al riutilizzo da parte di terzi;
- richiedere chiarimenti agli autori soltanto previa autorizzazione dell'utente.

La presenza di una licenza CC0, CC BY, MIT o Apache sul repository non costituisce da sola prova sufficiente per classificare un parlante come autorizzato alla clonazione.

**Non è previsto il reclutamento di nuovi volontari.** La campagna utilizzerà soltanto dataset con permessi espliciti verificabili, come richiesto dall'utente.

### 6.4 Gestione dell'eventuale insufficienza linguistica

Adottare i seguenti scenari in ordine di preferenza.

| Scenario | Disponibilità | Azione |
|---|---|---|
| A1 | Campione bilingue adeguato | Conferma H2 EN e IT |
| A2 | Una lingua con campione adeguato | Conferma H2 nella lingua disponibile |
| A3 | Campione ridotto ma autorizzato | Studio H2 esplorativo con intervalli di confidenza |
| A4 | Voci autorizzate soltanto per un motore specifico | Studio separato con quel motore |
| B | Nessuna fonte idonea | Nessuna nuova clonazione umana, documentazione del blocco |

Se un donatore anglofono autorizza la sintesi in italiano, si potrà aggiungere un esperimento cross-lingual separato. Non dovrà essere presentato come replica con parlanti madrelingua italiani.

### 6.5 Esperimento supplementare con identità sintetiche

Implementare comunque un esperimento distinto denominato `H2-S`.

Procedura:

1. Creare profili vocali completamente sintetici con diritti verificati.
2. Generare campioni di riferimento sintetici.
3. Utilizzare questi campioni come riferimento per una seconda sintesi, se consentito dai termini.
4. Confrontare la generazione diretta da descrizione con la generazione condizionata da un riferimento sintetico.
5. Mantenere identici testo, lingua, modello, configurazione e canale.

Questo esperimento consentirà di studiare l'effetto del meccanismo di condizionamento.

H2-S non sostituirà H2 sulle identità umane.

---

# PARTE III — Vincoli hardware e amministrazione delle risorse

## 7. Configurazione disponibile

Ho verificato direttamente la configurazione della macchina.

| Componente | Disponibilità |
|---|---|
| CPU | Intel Core i5-9400F |
| Core e thread | 6 / 6 |
| RAM disponibile al sistema | Circa 23,9 GiB |
| GPU | NVIDIA GeForce GTX 1650 |
| VRAM | 4.096 MiB |
| Driver NVIDIA | 621.47 |
| Sistema operativo | Windows |
| Disco F libero | Circa 179,7 GiB |
| Disco D libero | Circa 706,4 GiB |
| Disco C libero | Circa 10,2 GiB |
| Python progetto | 3.12 |
| Gestore dipendenze | uv |
| VoiceStudio | Disponibile |
| OmniVoice | Disponibile |
| VoxCPM2 | Backend rilevato |
| Supertonic-3 | Già utilizzato tramite ONNX CPU |

FFmpeg dispone già degli encoder e decoder necessari per:

- Opus;
- AAC;
- MP3;
- AMR-NB;
- AMR-WB;
- G.711 A-law;
- G.711 μ-law;
- G.722.

L'estensione alla telefonia simulata è quindi concretamente realizzabile senza acquistare hardware.

### 7.1 Regole inderogabili

- Nessun servizio cloud a pagamento.
- Nessun acquisto.
- Nessun costo di API.
- Nessuna modifica dell'hardware.
- Nessun aggiornamento distruttivo dell'ambiente v2.
- Nessuna modifica ai dati storici.
- Nessuna pubblicazione automatica.
- Nessun utilizzo di registrazioni personali provenienti da altri progetti.
- Nessun accesso a corpus soggetti a restrizioni attraverso aggiramenti.
- Nessuna riduzione della qualità scientifica allo scopo di produrre un risultato significativo.

### 7.2 Gestione del disco

Utilizzare come impostazione iniziale:

```yaml
storage:
  project_root: 'F:\Progetti\trace-spoof'
  research_root: 'F:\Progetti\trace-spoof\data\v3'
  minimum_free_f_gib: 40
  minimum_free_c_gib: 8
  additional_f_limit_gib: 130
  optional_archive_root: 'D:\TRACE-Spoof-v3'
  optional_archive_limit_gib: 250
  minimum_free_d_gib: 150
```

Il disco D potrà essere utilizzato per cache, archivi e dati temporanei della nuova campagna quando il percorso sarà autorizzato e disponibile.

In caso contrario, applicare una strategia streaming su F, conservando i master, i parametri e gli score, rigenerando le trasformazioni deterministiche quando necessario.

Nessuna cancellazione automatica dei materiali v1 o v2.

Prima di eliminare un artefatto temporaneo v3 verificare che sia riproducibile a partire da input integri e che il relativo manifest sia completo.

### 7.3 Gestione GPU

Un solo carico GPU impegnativo per volta.

| Operazione | Precisione iniziale | Batch iniziale |
|---|---|---:|
| OmniVoice | Configurazione nativa funzionante | 1 |
| AASIST | FP32 | 8 |
| RawNet2 | FP32 | 8 |
| Wav2Vec2 Gustking | FP16 | 8 |
| WavLM DavidCombei | FP16 | 12 |
| ECAPA | FP32 | 4 |
| Whisper small | INT8/FP16 | 1 |
| Nuovo SSL-AASIST | FP16, se verificata | 1 |
| Nuovi detector | FP32 iniziale | 1 |
| Codec neurali | CPU iniziale | 1 |

Regole operative:

1. Verificare la VRAM prima di iniziare ciascun lotto.
2. Mantenere almeno 3.200 MiB liberi prima di avviare i detector pesanti.
3. Impedire la contemporanea esecuzione di VoiceStudio e detector GPU.
4. Dimezzare il batch automaticamente in caso di OOM.
5. Ritentare fino a batch unitario.
6. In caso di ulteriore OOM, eseguire un pilota CPU.
7. Se il pilota CPU supera il budget disponibile, registrare il blocco.
8. Non installare driver sperimentali.
9. Non utilizzare overclock.
10. Salvare tempi, temperatura, RAM, VRAM e throughput.

---

## 8. Budget computazionale

Sono autorizzate **336 nuove ore attive**, indipendenti dalle ore già impiegate per v1 e v2.

### 8.1 Allocazione prevista

| Fase | Attività | Ore | Cumulativo |
|---|---|---:|---:|
| A | Audit e ricostruzione delle evidenze | 14 | 14 |
| B | Diritti, fonti e infrastruttura | 12 | 26 |
| C | Correzioni metodologiche e potenza | 18 | 44 |
| D | Nuova replica prospettica | 65 | 109 |
| E | H2 con voci autorizzate | 42 | 151 |
| F | Validazione esterna EN e IT | 21 | 172 |
| G | Nuovi canali acustici | 26 | 198 |
| H | Nuovi detector e generatori | 32 | 230 |
| I | Analisi forensi e approfondimenti | 16 | 246 |
| J | Calibrazione e fusione difensiva | 16 | 262 |
| K | Riproducibilità e packaging | 18 | 280 |
| L | Report e preparazione scientifica | 14 | 294 |
| **Riserva** | Errori, ripetizioni e ampliamenti | **42** | **336** |

Le durate sono stanziamenti iniziali, da aggiornare attraverso misurazioni reali.

### 8.2 Contabilità temporale

Il tempo attivo comprende:

- download;
- preprocessing;
- generazione;
- inferenza;
- controlli QC;
- analisi;
- compilazione;
- retry;
- esecuzioni fallite;
- verifica dei pacchetti.

Esclude:

- PC spento;
- sospensione;
- attesa di autorizzazioni;
- attesa di risposte esterne;
- attesa della peer review;
- periodi senza processi attivi della campagna.

I processi simultanei devono essere conteggiati mediante unione degli intervalli temporali.

Salvare un heartbeat almeno ogni 60 secondi, indipendente dall'avanzamento del ciclo principale.

### 8.3 Politica di riduzione

Se il budget si dimostra insufficiente, ridurre nell'ordine:

1. estensioni oltre il terzo generatore;
2. detector aggiuntivi oltre il sesto;
3. dimensione degli esperimenti esplorativi;
4. numero di trasformazioni combinate;
5. repliche stocastiche supplementari;
6. ampiezza dei sottoinsiemi forensi;
7. numero di frasi per parlante, prima del congelamento;
8. numero di parlanti, prima del congelamento e soltanto dopo rivalutazione della potenza.

Proteggere prioritariamente:

- validità dei dati;
- diritti;
- nuova validazione esterna;
- H2;
- conferma prospettica;
- riproducibilità;
- documentazione finale.

A 294 ore rivalutare la riserva.

A 320 ore interrompere l'avvio di nuovi esperimenti estesi.

A 336 ore fermare la campagna salvando lo stato completo.

Non dichiarare completate attività che non hanno superato i rispettivi controlli.

---

# PARTE IV — Architettura tecnica della versione 3.0

## 9. Organizzazione del repository

Lavorare su un branch dedicato denominato `codex/trace-spoof-v3`.

Preservare i comandi e i risultati storici.

Struttura prevista:

```text
trace-spoof/
├── PLAN_V3.md
├── configs/
│   └── v3/
│       ├── campaign.yaml
│       ├── cohorts.yaml
│       ├── detectors.yaml
│       ├── generators.yaml
│       ├── channels.yaml
│       ├── hypotheses.yaml
│       ├── rights.yaml
│       ├── quality.yaml
│       ├── statistics.yaml
│       ├── budget.yaml
│       └── release.yaml
├── src/tracespoof/
│   └── research_v3/
│       ├── cli.py
│       ├── campaign.py
│       ├── database.py
│       ├── budget.py
│       ├── resources.py
│       ├── provenance.py
│       ├── rights/
│       ├── datasets/
│       ├── generation/
│       ├── channels/
│       ├── detectors/
│       ├── metrics/
│       ├── statistics/
│       ├── forensics/
│       ├── reproducibility/
│       ├── reporting/
│       └── release/
├── sql/
│   └── research_v3.sql
├── data/
│   └── v3/
│       ├── campaign.duckdb
│       ├── snapshots/
│       ├── manifests/
│       ├── rights/
│       ├── sources/
│       ├── masters/
│       ├── trials/
│       ├── scores/
│       ├── quality/
│       ├── statistics/
│       ├── quarantine/
│       ├── checkpoints/
│       └── release/
├── reports/
│   └── v3/
├── docs/
│   └── v3/
└── tests/
    └── v3/
```

Le nuove pipeline dovranno riutilizzare le componenti v2 già corrette mediante adattatori.

Evitare duplicazioni ingiustificate di codice.

### 9.1 Interfaccia CLI

Aggiungere un gruppo `tracespoof v3`.

```powershell
uv run tracespoof v3 inspect
uv run tracespoof v3 init
uv run tracespoof v3 audit --legacy
uv run tracespoof v3 rights audit
uv run tracespoof v3 datasets inspect
uv run tracespoof v3 datasets acquire
uv run tracespoof v3 pilot
uv run tracespoof v3 power
uv run tracespoof v3 estimate
uv run tracespoof v3 freeze
uv run tracespoof v3 run --pipeline P21
uv run tracespoof v3 run --phase A
uv run tracespoof v3 run --all
uv run tracespoof v3 status
uv run tracespoof v3 pause
uv run tracespoof v3 resume
uv run tracespoof v3 verify --strict
uv run tracespoof v3 reproduce --level R1
uv run tracespoof v3 reproduce --level R2
uv run tracespoof v3 reproduce --level R3
uv run tracespoof v3 report
uv run tracespoof v3 release --dry-run
uv run tracespoof v3 release --package
```

Ogni comando significativo dovrà supportare, quando applicabile:

```text
--dry-run
--limit
--workers
--cohort
--detector
--generator
--condition
--resume
--offline
--json
--budget-hours
```

Nessun comando dovrà effettuare automaticamente push, deposito, pubblicazione o invio a terzi.

### 9.2 Database

Creare almeno le seguenti entità:

- `campaigns`;
- `pipeline_runs`;
- `pipeline_gates`;
- `execution_intervals`;
- `resource_snapshots`;
- `datasets`;
- `dataset_revisions`;
- `participants`;
- `voice_profiles`;
- `permissions`;
- `permission_evidence`;
- `source_assets`;
- `enrollment_assets`;
- `prompts`;
- `masters`;
- `generation_runs`;
- `generation_parameters`;
- `audio_quality`;
- `backgrounds`;
- `room_impulses`;
- `channel_transforms`;
- `trials`;
- `detectors`;
- `detector_checkpoints`;
- `detector_runs`;
- `scores`;
- `calibrations`;
- `hypotheses`;
- `statistical_tests`;
- `bootstrap_runs`;
- `release_assets`;
- `artifact_dependencies`;
- `external_replications`;
- `protocol_deviations`.

Le informazioni sensibili dovranno rimanere separate dalle strutture esportabili.

### 9.3 Integrità e idempotenza

Ogni artefatto dovrà possedere:

- identificatore deterministico;
- hash degli input;
- hash della configurazione;
- versione del codice;
- revisione del modello;
- identificatore dell'esecuzione;
- data UTC;
- stato;
- checksum dell'output;
- dipendenze;
- autorizzazioni applicabili.

Non utilizzare la sola esistenza del file come prova di completamento.

Alla ripresa:

1. verificare il manifest;
2. verificare l'hash;
3. verificare la configurazione;
4. verificare i permessi;
5. verificare la decodifica;
6. verificare la completezza;
7. riutilizzare il risultato soltanto dopo il superamento dei controlli.

Le scritture dovranno essere atomiche.

Gli output incompleti o corrotti dovranno essere posti in quarantena.

### 9.4 Stati dei gate

```text
PENDING
RUNNING
PASSED
FAILED
BLOCKED
PARTIAL
NOT_APPLICABLE
INVALIDATED
```

Regole:

- Un controllo obbligatorio saltato impedisce `PASSED`.
- Un input mancante impedisce il superamento del gate dipendente.
- Un cambiamento sostanziale della configurazione invalida i risultati derivati.
- Un permesso revocato invalida le operazioni interessate.
- `NOT_APPLICABLE` richiede una motivazione strutturata.
- Un blocco locale non deve impedire l'esecuzione dei rami indipendenti.

Il comando `verify --strict` dovrà controllare l'insieme dei gate previsti, anche quando il database è vuoto o incompleto.

---

# PARTE V — Piano operativo delle pipeline

## 10. Fase A — Audit e recupero scientifico

**Budget 14 ore.**

### P21 — Snapshot immutabile

Creare una fotografia verificabile delle versioni precedenti.

Registrare:

- commit Git;
- tag;
- file tracciati;
- configurazioni;
- database;
- versioni delle dipendenze;
- checkpoint;
- revisioni Hugging Face;
- versioni VoiceStudio;
- file audio;
- score;
- risultati;
- figure;
- tabelle;
- PDF;
- pacchetti di distribuzione.

Controllare anche eventuali hard link prima di qualsiasi modifica.

Evitare la duplicazione fisica dell'intero archivio quando non necessaria.

**G21 superato** quando l'inventario iniziale è completo, verificabile e protetto da sovrascritture accidentali.

### P22 — Audit di tutte le sovrapposizioni

Realizzare un motore unico di verifica tra coorti.

Confrontare ogni coppia D0–D4 e tutte le future coorti mediante:

1. identificatori originali normalizzati;
2. hash dei file;
3. hash del PCM decodificato;
4. hash dopo conversione mono a 16 kHz;
5. trascrizioni Unicode normalizzate;
6. fingerprint audio robusti alle ricodifiche;
7. sovrapposizioni temporali di segmenti;
8. eventuali similarità di identità vocale esclusivamente dove autorizzate.

Per le verifiche di similarità consentite, calibrare le soglie su coppie note di sviluppo e trattare i casi dubbi attraverso revisione separata.

Non tentare di identificare anagraficamente persone anonime.

Produrre:

```text
overlap_matrix.csv
overlap_matrix.parquet
duplicate_audio_report.json
speaker_overlap_report.json
text_overlap_report.json
near_duplicate_review.csv
```

Inserire come test di regressione obbligatorio la capacità di individuare i 72 file duplicati e i 7 parlanti condivisi già verificati.

### P23 — Rettifica D4

Conservare la D4 originale come `D4-legacy`.

Creare tre analisi di sensibilità:

| Sottoinsieme | Definizione |
|---|---|
| D4-a | Esclusione delle registrazioni identiche |
| D4-b | Esclusione completa dei parlanti sovrapposti |
| D4-c | Esclusione dei parlanti sovrapposti e abbinamento delle durate |

Per D4-b rimangono inizialmente 264 autentici provenienti da sette parlanti, prima degli ulteriori controlli.

Per ogni sottoinsieme:

- bilanciare le classi;
- mantenere la massima diversità dei generatori;
- applicare campionamento deterministico;
- ricalcolare tutti i detector;
- mantenere invariata la calibrazione D1;
- misurare la differenza rispetto ai risultati pubblicati;
- produrre intervalli di confidenza compatibili con i cluster disponibili.

Classificare queste analisi come retrospettive.

### P24 — Audit dei confondenti

Per ogni coorte costruire baseline che utilizzano esclusivamente:

- durata;
- RMS;
- loudness;
- silenzio iniziale e finale;
- attività vocale;
- numero di campioni;
- frequenza di campionamento originale;
- bitrate;
- estensione;
- numero di finestre;
- padding;
- WER;
- velocità di eloquio;
- distribuzione dell'energia spettrale.

Implementare tre livelli di controllo:

1. classificatori univariati;
2. regressione logistica con sole caratteristiche accessorie;
3. classificatore non lineare leggero con validazione per gruppi.

Utilizzare split per parlante e generatore quando applicabili.

Per i nuovi confronti abbinati, puntare a:

- differenza standardizzata assoluta inferiore a 0,10 sulle variabili di selezione;
- ROC-AUC della sola durata prossima a 0,50 nel sottoinsieme a finestre uniformi;
- revisione obbligatoria se una caratteristica di acquisizione supera AUC 0,60;
- obbligo di dichiarazione e analisi di sensibilità se supera 0,70.

Le caratteristiche che possono essere conseguenze della generazione, come WER e durata sintetica, dovranno essere analizzate anche come possibili mediatori. Non eliminarle indiscriminatamente dal campione principale.

### P25 — Audit dei risultati e delle implementazioni

Verificare:

- corrispondenza tra nome del detector e architettura;
- forma dei tensori;
- orientamento delle classi;
- gestione dei logits;
- polarità;
- preprocessing;
- frequenza di campionamento;
- normalizzazione;
- segmentazione;
- calibrazione;
- soglie;
- classificazione dei verdetti;
- coerenza tra report e risultati.

Creare un documento di rettifica scientifica v2 con quattro colonne:

| Affermazione storica | Evidenza | Correzione | Impatto |
|---|---|---|---|

Non modificare retroattivamente il protocollo preregistrato.

---

## 11. Fase B — Autorizzazioni e acquisizione

**Budget 12 ore.**

### P26 — Registro dei diritti

Implementare un registro granulare per ciascuna fonte.

Ogni record dovrà distinguere:

```yaml
asset_id: example
source_revision: example
license_id: example
rights:
  download: UNVERIFIED
  storage: UNVERIFIED
  analysis: UNVERIFIED
  transformation: UNVERIFIED
  voice_replication: UNVERIFIED
  speaker_embedding: UNVERIFIED
  model_training: UNVERIFIED
  score_distribution: UNVERIFIED
  audio_distribution: UNVERIFIED
speaker_permission: UNVERIFIED
evidence:
  source_url: null
  verified_at: null
  document_sha256: null
revocation:
  last_checked_at: null
  revoked: false
```

Stati ammessi per ogni operazione:

```text
AUTHORIZED
RESTRICTED
PROHIBITED
UNVERIFIED
REVOKED
```

Per la clonazione di donatori umani richiedere contemporaneamente:

- provenienza verificata;
- autorizzazione esplicita alla replica;
- ammissibilità dell'uso sperimentale;
- verifica dell'ambito di consenso;
- assenza di revoca nota;
- condizioni compatibili con il modello utilizzato.

In caso di dubbio interrompere esclusivamente l'operazione interessata.

### P27 — Acquisizione dei corpus

Fonti prioritarie:

| Risorsa | Impiego |
|---|---|
| MLS EN/IT | Autentici della replica controllata |
| Kyutai Voice Donations | Riferimenti candidati per H2 |
| MLAAD completo | Validazione multigeneratore EN/IT |
| M-AILABS | Autentici corrispondenti a MLAAD |
| MULTISpoof | Validazione esterna italiana alternativa |
| OpenSLR 28 | Risposte impulsive reali |
| OpenSLR 26 | Risposte impulsive simulate |
| DEMAND | Rumori ambientali |
| VoxPopuli EN/IT | Eventuale validazione supplementare su parlato differente |

[MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) raccomanda di utilizzare le registrazioni autentiche corrispondenti di M-AILABS.

[MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) è presentato dagli autori come sottoinsieme per prototipazione e debugging. La sua struttura comprende anche materiale autentico, che dovrà essere verificato per recuperare gli abbinamenti disponibili.

[MULTISpoof](https://huggingface.co/datasets/purdueviperlab/MULTISpoof) comprende l'italiano e sintetici prodotti attraverso sei metodi. La sua derivazione da MLS rende obbligatorio il controllo delle sovrapposizioni.

[VoxPopuli](https://github.com/facebookresearch/voxpopuli) potrà fornire un dominio supplementare di parlato spontaneo o istituzionale, limitatamente alle analisi autorizzate.

Procedura di acquisizione:

1. Ispezionare i metadati prima del download.
2. Identificare le condizioni di accesso.
3. Accertare la licenza per l'operazione specifica.
4. Stimare dimensioni e tempi.
5. Preferire streaming selettivo.
6. Scaricare soltanto i file necessari.
7. Verificare i checksum.
8. Registrare le revisioni.
9. Gestire separatamente errori HTTP 401, 403, 404, timeout e corruzioni.
10. Non trattare un errore temporaneo come indisponibilità definitiva.

Per MLAAD completo preparare il flusso di richiesta di accesso ufficiale. L'accettazione di termini, la condivisione di informazioni personali e i contatti con gli autori richiederanno autorizzazione specifica.

### P28 — Gestione dei dati sensibili

Separare:

- archivio delle autorizzazioni;
- riferimenti vocali;
- profili VoiceStudio;
- embedding;
- audio sintetici derivati da donatori;
- dati aggregati;
- file distribuibili.

Documentare i percorsi effettivamente utilizzati da VoiceStudio, comprese cronologia e cache.

Definire procedure per:

- revoca;
- blocco dei discendenti di un asset;
- aggiornamento della lista dei donatori;
- rimozione autorizzata dei materiali;
- rigenerazione dei pacchetti interessati;
- registrazione delle rettifiche.

Non ripubblicare campioni di enrollment o embedding individuali.

---

## 12. Fase C — Metodologia statistica e preregistrazione

**Budget 18 ore.**

### P29 — Motore indipendente delle metriche

Implementare e verificare:

- ROCCH-EER;
- EER empirico;
- ROC-AUC;
- PR-AUC;
- minDCF;
- actDCF;
- FAR;
- FRR;
- balanced accuracy;
- Cllr;
- minCllr;
- perdita di calibrazione;
- Brier score;
- expected calibration error;
- curve ROC;
- curve DET;
- curve di affidabilità;
- errori a soglie operative prefissate.

Confrontare le implementazioni con una seconda implementazione numerica indipendente e, dove applicabile, con il [protocollo ufficiale ASVspoof 5](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf) e il [codice ufficiale](https://github.com/asvspoof-challenge/asvspoof5).

Mantenere come configurazione principale:

```yaml
p_bonafide: 0.95
p_spoof: 0.05
c_miss: 1.0
c_fa: 10.0
```

Per un LLR orientato positivamente verso gli autentici, utilizzare la soglia bayesiana:

$$
\tau_B =
\log \frac{C_{fa}P_{spoof}}
{C_{miss}P_{bonafide}}
$$

Con i valori indicati:

$$
\tau_B \approx -0,641854
$$

La soglia zero utilizzata in alcune valutazioni v2 dovrà essere conservata come confronto storico distinto.

Verificare che:

- `actDCF` alla soglia ottimale coincida con `minDCF`;
- i pareggi siano trattati uniformemente;
- l'inversione dei punteggi produca l'effetto atteso;
- i gruppi con una classe mancante restituiscano una metrica indefinita;
- i valori non finiti siano registrati prima dell'esclusione;
- gli score grezzi siano distinti dai rapporti di verosimiglianza calibrati;
- gli arrotondamenti avvengano esclusivamente nella presentazione.

### P30 — Nuova analisi di potenza

Utilizzare i dati storici per stimare:

- variabilità tra parlanti;
- variabilità tra profili sintetici;
- variabilità tra testi;
- correlazione tra detector;
- correlazione tra condizioni;
- correlazione tra diffusion steps;
- variabilità tra generatori;
- sensibilità alla qualità audio.

Simulare almeno:

```yaml
test_speakers: [32, 48, 64, 80, 96, 112, 128]
prompts_per_speaker: [6, 8, 10, 12, 16]
development_speakers: [12, 16, 20, 24]
variance_multiplier: [1.0, 1.25, 1.5]
```

Per ciascuna configurazione simulare le distribuzioni dei punteggi e calcolare gli stessi contrasti utilizzati nell'analisi finale.

Eseguire:

- 1.000 simulazioni per configurazione nella selezione preliminare;
- 5.000 simulazioni per le configurazioni finaliste;
- controlli con effetti nulli;
- controlli con effetti noti positivi e negativi;
- controlli con dipendenze tra osservazioni;
- correzioni per confronti multipli.

Utilizzare algoritmi vettorializzati, bootstrap a pesi e benchmark di costo. Evitare una moltiplicazione incontrollata di simulazioni annidate.

Obiettivi:

- potenza desiderata ≥90%;
- potenza minima di pianificazione ≥80%;
- controllo dell'errore familiare al 5%;
- intervalli di confidenza della potenza simulata;
- stima dell'effetto minimo rilevabile quando il target è irraggiungibile.

### P31 — Contrasti da congelare

#### H1 — Effetto dei diffusion steps

Primari:

- variazione EER tra 8 e 32 step su C0 per i quattro detector storici;
- confronto diretto della sensibilità media dei due detector raw contro i due classificatori SSL.

Secondari:

- 8→16;
- 16→32;
- pendenza rispetto a `log2(steps)`;
- monotonicità;
- interazione con lingua;
- interazione con origine della voce;
- interazione con il canale;
- interazione con durata e qualità.

Non estendere automaticamente una conclusione ottenuta con due checkpoint a tutti i modelli SSL.

#### H2 — Origine dell'identità vocale

Primari:

- differenza EER designed meno cloned su C0;
- differenza Cllr calibrato tra designed e cloned su C0;
- entrambi per i quattro detector storici.

La formulazione iniziale di H2 riguarda uno spostamento delle distribuzioni e della calibrazione. La direzione dell'effetto dovrà quindi essere riportata separatamente.

Analisi supplementari:

- minCllr;
- actDCF;
- FAR;
- distribuzione dei punteggi;
- quantili;
- distanza Wasserstein;
- effetti standardizzati;
- interazioni con lingua, step, canale e stile.

I dati D0 mostrano differenze EER designed meno cloned pari a circa −1,66, −1,53, −2,71 e −5,18 pp rispettivamente per i quattro detector, senza significatività corretta sufficiente per una conclusione generale.

Questi risultati guideranno la pianificazione e rimarranno esplorativi.

#### H3 — Interazione rumore e compressione

Per ogni metrica $M$:

$$
I_5=M(C4b)-M(C2)-M(C3b)+M(C0)
$$

$$
I_{15}=M(C4a)-M(C2)-M(C3a)+M(C0)
$$

Primari:

- interazione EER a 5 dB;
- interazione minDCF a 5 dB;
- quattro detector storici.

Secondari:

- interazione a 15 dB;
- actDCF;
- FAR;
- FRR;
- Cllr;
- effetti su scala logit;
- verifica della saturazione vicino al livello casuale;
- interazione sui nuovi codec.

Un'interazione negativa significativa dovrà essere classificata come contraria alla previsione di superadditività.

#### H4 — Robustezza di WavLM

Ripetere i sei confronti principali:

- WavLM contro AASIST su C3b e C4b;
- WavLM contro RawNet2 su C3b e C4b;
- WavLM contro Wav2Vec2 Gustking su C3b e C4b.

Distinguere:

1. prestazione assoluta;
2. degrado relativo rispetto a C0;
3. robustezza di calibrazione;
4. differenza EN–IT;
5. generalizzazione verso nuovi generatori;
6. generalizzazione verso corpus esterni.

### P32 — Regole statistiche

Configurazione predefinita:

```yaml
bootstrap:
  preliminary_replicates: 2000
  final_replicates: 10000
  confidence_level: 0.95
  stratify_by_language: true
  preserve_prompt_pairing: true

multiplicity:
  primary: holm
  exploratory: benjamini_hochberg
  alpha: 0.05

equivalence_margins:
  eer_percentage_points: 3.0
  far_percentage_points: 5.0
  frr_percentage_points: 5.0
  dcf: 0.05
  cllr_bits: 0.05
  auc: 0.03
  cosine: 0.03
```

Applicare Holm all'insieme dei contrasti primari effettivamente congelati. Mantenere separata la riproduzione storica dei 18 contrasti D2.

Per l'equivalenza implementare formalmente TOST, riportando gli intervalli appropriati e correggendo la famiglia dei test di equivalenza.

Per i nuovi risultati salvare distintamente:

```text
effect_estimate
confidence_interval
raw_p_value
adjusted_p_value
expected_direction
observed_direction
practical_margin
equivalence_p_value
directional_verdict
equivalence_verdict
evidence_status
```

Classificazioni ammesse:

- `CONFIRMED`;
- `CONTRARY`;
- `EQUIVALENT`;
- `INCONCLUSIVE`;
- `EXPLORATORY`;
- `UNIDENTIFIABLE`;
- `UNDERPOWERED`;
- `UNVERIFIED`.

Utilizzare bootstrap gerarchico parlante → prompt, preservando insieme le condizioni, le sorgenti, gli step e i detector dello stesso gruppo.

Per D4 e per i corpus esterni utilizzare una procedura a cluster coerente con le dipendenze tra parlanti autentici, generatori, testi e identità sintetiche. Non sostituire automaticamente un'identità sintetica sconosciuta con l'identificatore del generatore.

### P33 — Preregistrazione

Produrre:

```text
docs/v3/preregistration.md
docs/v3/preregistration.json
docs/v3/hypothesis_registry.csv
docs/v3/statistical_analysis_plan.md
docs/v3/protocol_deviations.md
```

Congelare prima dell'accesso ai risultati confermativi:

- dimensione campionaria;
- coorti;
- criteri di inclusione;
- esclusioni;
- contrasto primario;
- segno atteso;
- margine di equivalenza;
- calibrazione;
- gestione dei dati mancanti;
- correzione multipla;
- seed;
- criteri di arresto;
- criteri di replica.

Produrre commit e tag locali `prereg-v3.0`.

L'eventuale preregistrazione pubblica su OSF dovrà precedere l'osservazione degli esiti e richiederà autorizzazione specifica.

---

## 13. Fase D — Replica prospettica completa

**Budget 65 ore.**

### P34 — Nuova struttura delle coorti

| Coorte | Funzione | Target |
|---|---|---:|
| D0–D4 | Storico immutabile | Esistente |
| D5 | Sviluppo e calibrazione v3 | 16 parlanti |
| D6 | Conferma indipendente EN/IT | 64 parlanti |
| D7 | Identità autorizzate H2 | 64 donatori, se disponibili |
| D8 | Corpus esterno inglese | 500+500 audio |
| D9 | Corpus esterno italiano | 500+500 audio |
| D10 | Generalizzazione tra motori | 320 prompt condivisi |
| D11 | Canali estesi | Sottoinsieme stratificato |
| D12 | Dominio supplementare | Disponibilità e budget |
| D13 | Valutazione percettiva | Campione stratificato |

D5 e D6 dovranno essere completamente nuove rispetto alle coorti storiche.

Il target iniziale sarà 80 nuovi parlanti × 12 prompt, modificabile soltanto in base a P30 e alla disponibilità delle fonti prima del congelamento.

Il corpus MLS italiano ha una disponibilità di parlanti più limitata dell'inglese. La [scheda MLS](https://huggingface.co/datasets/facebook/multilingual_librispeech) riporta 65 parlanti italiani nel training e ulteriori gruppi di sviluppo e test. Questo rende necessario verificare tempestivamente il residuo effettivamente utilizzabile dopo D0–D2.

Se insufficiente:

1. ricercare ulteriori parlanti negli split autorizzati;
2. valutare un secondo corpus compatibile;
3. registrare esplicitamente la provenienza;
4. introdurre la provenienza come fattore sperimentale;
5. evitare che una lingua coincida interamente con un solo diverso dominio di acquisizione;
6. ridimensionare il disegno secondo le regole preregistrate.

### P35 — Pilota della nuova campagna

Utilizzare inizialmente otto parlanti D5 e quattro frasi per parlante.

Eseguire:

- 32 autentici;
- 96 generazioni designed;
- eventuali cloni autorizzati nel solo sviluppo;
- sette condizioni;
- quattro detector;
- ASR;
- controlli di qualità;
- verifica dei seed;
- verifica delle interruzioni.

Misurare per ogni operazione:

- media;
- mediana;
- p90;
- p95;
- RAM;
- VRAM;
- spazio;
- errori;
- timeout;
- retry;
- throughput.

Il precedente pilota ha misurato una media di sintesi di circa 38,47 secondi e un p90 di 66,87 secondi. I dati di produzione mostrano anche p90 superiori a 80 secondi.

Utilizzare quindi nuove misurazioni e una proiezione prudenziale con margine minimo del 20%.

### P36 — Generazione controllata

Configurazione nominale D5+D6:

- 80 parlanti;
- 12 prompt ciascuno;
- 960 frasi;
- 960 autentici;
- 2.880 designed;
- 3.840 master complessivi;
- 26.880 trial su sette condizioni;
- 107.520 score sui quattro detector storici.

I conteggi escludono le ulteriori ripetizioni e H2.

Creare un profilo Phantom distinto per ciascun blocco di parlante.

Verificare che le descrizioni vengano realmente interpretate dal backend, registrando:

- attributi riconosciuti;
- attributi ignorati;
- lingua;
- versione del profilo;
- strategia di identità;
- eventuale audio di riferimento sintetico;
- seed quando disponibile;
- parametri effettivamente applicati.

Verificare che descrizioni nominalmente diverse non vengano tutte ridotte alla stessa configurazione interna.

### P37 — Qualità linguistica e acustica

Eseguire ASR su tutti i master autorizzati.

Registrare:

- testo di riferimento originale;
- trascrizione originale;
- normalizzazione;
- lingua rilevata;
- WER;
- CER;
- inserimenti;
- cancellazioni;
- sostituzioni;
- ripetizioni;
- allucinazioni;
- clipping;
- durata;
- loudness;
- true peak;
- silenzi;
- attività vocale;
- velocità;
- F0;
- caratteristiche spettrali.

Classificare il WER nelle fasce:

```text
0–10%
10–20%
20–40%
>40%
```

L'audit mostra una mediana WER italiana sensibilmente superiore all'inglese già negli autentici D1/D2.

Per questo motivo:

- calibrare la severità delle soglie rispetto alla lingua;
- effettuare un secondo controllo con un modello ASR differente su un sottoinsieme bilanciato;
- non eliminare automaticamente i campioni sulla base del solo WER;
- pubblicare risultati sui validi tecnici e sul sottoinsieme QC.

### P38 — Applicazione uniforme delle condizioni

Conservare le sette condizioni storiche.

| ID | Trasformazione |
|---|---|
| C0 | WAV normalizzato |
| C1 | Opus 16 kbps, VoIP |
| C2 | Opus 32 kbps, audio |
| C3a | Background a +15 dB |
| C3b | Background a +5 dB |
| C4a | Background +15 dB e Opus 32 |
| C4b | Background +5 dB e Opus 32 |

Per ogni gruppo di testo creare un'unica ricetta condivisa.

```text
channel_recipe_id
prompt_group_id
background_asset_id
background_offset_samples
duration_reference_samples
target_snr_db
normalization_parameters
codec_parameters
random_seed
```

Calcolare l'offset sulla durata massima di tutti i master abbinati, compresi quelli degli altri generatori già selezionati.

Applicare la stessa ricetta a ogni classe.

Per confronti aggiunti successivamente ricostruire entrambe le classi con la nuova ricetta.

### P39 — Verifica indipendente DSP

Implementare:

- stima dell'attività vocale conforme al riferimento P.56 scelto;
- metodo storico separato;
- verifica indipendente dell'SNR;
- misurazione del loudness effettivo prima e dopo la trasformazione;
- true peak mediante oversampling;
- controllo del ritardo codec;
- controllo della deriva temporale;
- bitrate effettivo;
- verifica della banda passante.

Obiettivi di accettazione:

- SNR verificato entro ±0,5 dB per almeno il 99% dei mixing validi;
- nessuna saturazione PCM introdotta dal pipeline;
- nessun campione non finito;
- durata coerente dopo compensazione del ritardo;
- identità dei parametri di gruppo verificata automaticamente;
- deviazioni di loudness registrate, incluse quelle dovute al limiting.

### P40 — Inferenza e conferma

Eseguire l'inferenza dopo il completamento del QC.

Calibrare esclusivamente su D5.

Congelare:

- polarità;
- calibrazione logistica;
- soglia ottimale di sviluppo;
- soglia pulita;
- soglia multicanale;
- parametri della fusione prevista;
- trasformazioni delle caratteristiche.

Mantenere D6 cieca durante la produzione.

Consentire la visualizzazione di conteggi, tempo, errori e completezza, escludendo metriche comparative per detector e ipotesi fino allo sblocco.

Sbloccare D6 soltanto dopo:

- completamento del QC;
- verifica dell'isolamento;
- chiusura del campione;
- protocollo congelato;
- calibrazione D5 congelata;
- integrità dei punteggi prevista dal disegno.

---

## 14. Fase E — Conferma prospettica H2

**Budget 42 ore.**

### P41 — Disegno sperimentale delle identità autorizzate

Obiettivo nominale:

- 64 donatori;
- 8 prompt per donatore;
- 512 blocchi di testo;
- 3 diffusion steps;
- 1.536 generazioni clonate;
- 1.536 generazioni designed abbinate, riutilizzabili da D6 se compatibili;
- 512 autentici di riferimento per il confronto.

Se tutte le condizioni risultano disponibili:

| Elemento | Quantità |
|---|---:|
| Master nel confronto | 3.584 |
| Trial su sette condizioni | 25.088 |
| Score sui quattro detector | 100.352 |

Questi conteggi includono eventuali dati condivisi con D6. Il totale globale dovrà deduplicarli.

Se il donatore dispone soltanto di un breve campione di enrollment, utilizzare autentici indipendenti comuni a entrambi i gruppi sintetici.

In questo caso definire esplicitamente H2 come confronto di rilevabilità tra due origini sintetiche contro la stessa distribuzione autentica.

Non dichiarare un confronto intra-parlante naturale quando mancano registrazioni autentiche separate dello stesso donatore.

### P42 — Abbinamento controllato

Per ciascun blocco:

1. selezionare un'identità autorizzata;
2. assegnare un profilo designed corrispondente per caratteristiche acustiche generali;
3. assegnare un testo indipendente dall'enrollment;
4. mantenere la stessa lingua;
5. mantenere la stessa versione di OmniVoice;
6. mantenere parametri equivalenti di sintesi;
7. generare i tre livelli di step;
8. applicare le medesime condizioni acustiche;
9. registrare il percorso di condizionamento effettivo;
10. effettuare QC senza utilizzare i punteggi dei detector.

Non ottimizzare individualmente la somiglianza verso il donatore sulla base dei risultati dei detector.

### P43 — Analisi delle differenze

Calcolare:

- EER per identità e origine;
- Cllr e minCllr;
- perdita di calibrazione;
- effetti standardizzati;
- distribuzione dei punteggi;
- variabilità interna al profilo;
- influenza della durata;
- influenza dell'enrollment;
- influenza del SNR;
- sensibilità al singolo donatore;
- interazioni tra detector e origine.

Implementare modelli a effetti misti dove identificabili, con effetti casuali associati ai blocchi di identità e ai prompt.

In caso di mancata convergenza registrare il problema e utilizzare il bootstrap gerarchico preregistrato come analisi primaria.

### P44 — Ripetibilità e variabilità delle generazioni

Costruire due esperimenti distinti.

**Esperimento R-A**

Ripetere la generazione mantenendo invariati tutti i parametri. Verificare identità byte, PCM e score.

**Esperimento R-B**

Eseguire tre realizzazioni con seed differenti su un sottoinsieme stratificato del 10% dei blocchi, se il backend consente il controllo verificabile del seed.

Registrare:

- seed richiesto;
- seed effettivo;
- revisione;
- cache hit;
- hash del PCM;
- differenze tra punteggi;
- variabilità EER;
- variabilità delle caratteristiche acustiche.

Se l'interfaccia MCP non rende possibile la prova, predisporre un adattatore locale isolato per il backend nativo di OmniVoice.

Il nuovo adattatore dovrà essere verificato contro VoiceStudio su un campione di sviluppo prima dell'utilizzo scientifico.

Non considerare indipendenti file identici.

---

## 15. Fase F — Validazione esterna bilingue

**Budget 21 ore.**

### P45 — Nuova coorte D8 inglese

Priorità delle fonti:

1. MLAAD completo con corrispondenti autentici M-AILABS;
2. MLAAD-tiny con autentici originali corrispondenti, quando identificabili;
3. ulteriore corpus pubblico autorizzato con autentici e sintetici documentati.

Target iniziale:

- 500 autentici;
- 500 sintetici;
- almeno 20 parlanti autentici quando disponibili;
- massima diversità possibile di generatori;
- massimo 10% del campione assegnato a un singolo generatore, quando la disponibilità lo permette.

Verificare l'indipendenza di ciascun elemento da D0–D7.

### P46 — Nuova coorte D9 italiana

Ordine di acquisizione:

1. MLAAD italiano completo;
2. MULTISpoof italiano;
3. ulteriori corpus italiani verificati;
4. campione prodotto internamente con altro motore, classificato separatamente come validazione cross-generator.

Target:

- 500 autentici;
- 500 sintetici;
- diversità di parlanti;
- diversità dei generatori;
- corrispondenza linguistica e testuale;
- distribuzioni di durata controllate.

Una coorte prodotta internamente non dovrà sostituire nominalmente la validazione esterna.

### P47 — Tre protocolli di valutazione esterna

Per D8 e D9 realizzare:

#### Protocollo E1 — Distribuzione originale

Valutare il corpus nella sua forma nativa, documentando codec, durata e acquisizione.

#### Protocollo E2 — Distribuzione abbinata

Abbinare le classi per:

- durata;
- lingua;
- provenienza;
- caratteristiche di acquisizione;
- disponibilità dei testi;
- qualità tecnica.

#### Protocollo E3 — Finestra uniforme

Utilizzare finestre da 64.600 campioni a 16 kHz per tutti gli elementi di durata sufficiente.

Gestire separatamente i file corti.

Confrontare:

- finestra centrale;
- finestre iniziali e finali;
- tre crop;
- segmentazione con padding;
- aggregazione multipla.

### P48 — Analisi della generalizzazione

Produrre:

- metriche pooled;
- macro-media per generatore;
- macro-media per parlante, ove identificabile;
- macro-media per lingua;
- prestazione del generatore peggiore;
- distribuzione dei ranking;
- intervalli di confidenza;
- sensibilità all'esclusione di un singolo generatore;
- sensibilità all'esclusione di un singolo parlante;
- degrado rispetto alla coorte controllata;
- deriva di calibrazione.

Classificare la relazione tra ciascun checkpoint e il corpus esterno come:

```text
DOCUMENTED_INDEPENDENT
PLAUSIBLY_INDEPENDENT
KNOWN_OVERLAP
UNKNOWN_TRAINING_DATA
```

La classificazione dovrà derivare da fonti verificabili.

---

## 16. Fase G — Nuovi canali acustici

**Budget 26 ore.**

### P49 — Estensione delle condizioni

Implementare le condizioni seguenti, conservando le sette precedenti.

| ID | Nuova condizione |
|---|---|
| C5a | Opus 16 kbps, modalità audio |
| C5b | Opus 32 kbps, modalità VoIP |
| C6a | AAC-LC 32 kbps |
| C6b | AAC-LC 64 kbps |
| C7a | MP3 32 kbps |
| C7b | MP3 64 kbps |
| C8a | G.711 A-law |
| C8b | G.711 μ-law |
| C8c | G.722 |
| C9a | AMR-NB 12,2 kbps |
| C9b | AMR-WB 12,65 kbps |
| C9c | AMR-WB 23,85 kbps |
| C10a | EnCodec 3 kbps |
| C10b | EnCodec 6 kbps |
| C10c | EnCodec 12 kbps |
| C11a | Riverbero lieve |
| C11b | Riverbero medio |
| C11c | Riverbero intenso |
| C12a | Background a 0 dB |
| C12b | Background a +10 dB |
| C12c | Background a +20 dB |
| C13a | Doppia codifica Opus |
| C13b | AAC seguito da Opus |
| C13c | AMR-WB seguito da Opus |
| C14a | Riverbero e background |
| C14b | Riverbero e Opus |
| C14c | Riverbero, background e Opus |
| C15a | Limitazione di banda telefonica senza codec |
| C15b | Perdita simulata di pacchetti con recupero codec verificato |
| C15c | Catena di ricampionamento multipla |

Aggiungere controlli di ricampionamento che permettano di distinguere l'effetto del codec dall'effetto della conversione di frequenza.

### P50 — Codec neurali

Utilizzare inizialmente [EnCodec ufficiale](https://github.com/facebookresearch/encodec).

Il modello mono a 24 kHz supporta diversi bitrate, inclusi 3, 6 e 12 kbps.

Procedura:

1. controllare licenza del codice e dei pesi;
2. fissare revisione e configurazione;
3. verificare la compatibilità locale;
4. eseguire il pilota CPU;
5. misurare il fattore tempo reale;
6. produrre un controllo 16→24→16 kHz senza codec;
7. compensare ritardi e padding;
8. eseguire le valutazioni.

Valutare un secondo codec neurale, come DAC, soltanto dopo aver completato il nucleo obbligatorio e verificato compatibilità e licenze.

### P51 — Riverbero reale

Utilizzare prioritariamente:

- [OpenSLR 28](https://www.openslr.org/28/) per RIR misurate;
- [OpenSLR 26](https://www.openslr.org/26/) per RIR simulate.

Classificare le RIR tramite il tempo di riverbero stimato.

| Categoria | RT60 indicativo |
|---|---|
| Lieve | 0,2–0,4 s |
| Medio | 0,4–0,8 s |
| Intenso | 0,8–1,5 s |

Per ogni trasformazione registrare:

- sorgente;
- stanza;
- posizione;
- risposta impulsiva;
- RT60;
- rapporto diretto-riverberato, se disponibile;
- normalizzazione;
- ritardo;
- gestione della coda;
- aggiunta del rumore.

Condividere la stessa RIR tra tutte le sorgenti appartenenti al medesimo blocco.

### P52 — Telefonia e trasmissione reale

Implementare:

- filtro di banda stretta;
- conversione a 8 kHz per i codec narrowband;
- conversione a 16 kHz per wideband;
- ricostruzione uniforme a 16 kHz;
- controllo del ritardo;
- verifica dei bitrate supportati.

Aggiungere un esperimento separato di riproduzione e ricattura acustica se il PC dispone di uscita audio e microfono adeguati, senza richiedere nuovi acquisti.

Per chiamate effettive, dispositivi personali o applicazioni esterne richiedere autorizzazione specifica e utilizzare soltanto materiale autorizzato.

Una simulazione locale G.711 non dovrà essere descritta come misurazione di una vera rete PSTN.

### P53 — Disegno efficiente delle nuove condizioni

Evitare il prodotto cartesiano completo sull'intero corpus.

Creare un pannello di 128–256 gruppi di prompt stratificati per:

- lingua;
- parlante;
- origine;
- motore;
- step;
- qualità.

Valutare tutte le condizioni estese sul pannello.

Estendere le condizioni prioritarie a campioni maggiori secondo un ordine congelato prima di osservare gli esiti:

1. AMR-WB;
2. G.711;
3. EnCodec;
4. riverbero reale;
5. riverbero più rumore più Opus;
6. AAC;
7. doppia codifica.

---

## 17. Fase H — Espansione dei generatori e dei detector

**Budget 32 ore.**

### P54 — Generator zoo

| Generatore | Ruolo | Priorità |
|---|---|---|
| OmniVoice | Generatore principale | Obbligatorio |
| Supertonic-3 | Generatore indipendente CPU | Obbligatorio |
| VoxCPM2 | Nuova architettura candidata | Alta |
| Altro TTS leggero EN/IT | Ulteriore generalizzazione | Alta |
| KittenTTS | Controllo leggero nelle lingue supportate | Supplementare |
| OmniVoice GGUF | Sensibilità alla quantizzazione | Supplementare |

VoiceStudio rileva già alcuni backend aggiuntivi.

La [scheda ufficiale VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) indica supporto per italiano e inglese, ma riporta circa 8 GB di VRAM nella configurazione di riferimento.

Il relativo pilota dovrà pertanto verificare:

- effettiva disponibilità dei pesi;
- eventuale modalità CPU;
- offload compatibile;
- configurazioni a memoria ridotta già supportate;
- qualità e velocità;
- assenza di paging eccessivo.

Se VoxCPM2 non è sostenibile, selezionare un motore alternativo leggero con preset ufficiali EN/IT e termini verificati.

Una diversa quantizzazione dello stesso modello non conterà come nuovo generatore indipendente.

Per ciascun motore aggiuntivo:

- utilizzare inizialmente 32 prompt;
- successivamente 128;
- estendere fino a 320 se sostenibile;
- bilanciare le lingue;
- utilizzare le stesse ricette acustiche;
- non equiparare gli step di architetture differenti.

### P55 — Detector zoo

Conservare i quattro modelli storici e introdurre nuovi candidati.

| Detector | Funzione |
|---|---|
| AASIST | Baseline raw storica |
| RawNet2 | Baseline raw storica |
| Wav2Vec2 Gustking | Classificatore SSL storico |
| WavLM DavidCombei | Classificatore SSL storico |
| AASIST-L | Baseline raw leggera |
| SSL-AASIST autentico | Verifica dell'architettura originariamente dichiarata |
| LFCC-GMM | Baseline classica CPU |
| LFCC-LCNN o altro detector indipendente verificato | Ulteriore confronto |

[AASIST e AASIST-L](https://github.com/clovaai/aasist) dispongono di implementazioni e modelli preaddestrati ufficiali.

Per l'autentico SSL-AASIST utilizzare come riferimento il [repository degli autori](https://github.com/TakHemlata/SSL_Anti-spoofing).

Le dipendenze storiche di quest'ultimo richiedono un ambiente isolato.

Non alterare la combinazione Python/PyTorch funzionante del progetto principale.

Per ciascun candidato:

1. controllare la provenienza;
2. verificare la licenza dei pesi;
3. verificare la possibilità di acquisirli;
4. documentare i dataset di training;
5. creare una scheda del modello;
6. convalidare l'inferenza su un campione noto;
7. confrontare il wrapper con la procedura originale;
8. misurare VRAM e tempi;
9. congelare il preprocessing;
10. impedire qualsiasi calibrazione sui test.

Una baseline che deve essere addestrata richiederà un insieme di training indipendente e autorizzato.

Se non disponibile, classificarla come bloccata e utilizzare il successivo candidato compatibile.

### P56 — Studio di precisione numerica

Estendere FP16 contro FP32 oltre i 280 file storici.

Target minimo:

- 500 file stratificati per ciascun detector SSL;
- entrambi i linguaggi;
- classi bilanciate;
- C0, C2, C3b, C4b;
- almeno un codec neurale;
- almeno una condizione telefonica.

Calcolare:

- errore assoluto massimo;
- errore mediano;
- p95;
- p99;
- correlazione Pearson;
- correlazione Spearman;
- variazione EER;
- variazione minDCF;
- variazione actDCF;
- inversione delle decisioni a soglia congelata.

Richiedere revisione se:

- ΔEER supera 1 pp;
- ΔminDCF supera 0,02;
- le decisioni cambiano in misura sostanziale;
- compaiono NaN o infiniti.

Misurare anche il costo in secondi per minuto di audio e il picco di memoria.

---

# PARTE VI — Approfondimenti scientifici

## 18. Fase I — Analisi forense e domande supplementari

**Budget 16 ore.**

### P57 — RQ5, calibrazione e prevalenza

Confrontare:

1. soglia ottimale teorica;
2. soglia pulita congelata;
3. calibrazione multicanale;
4. calibrazione per canale noto;
5. calibrazione globale indipendente dal canale.

Simulare popolazioni di 10.000 casi alle prevalenze:

```text
0,1%
1%
5%
10%
50%
```

Riportare:

- falsi positivi;
- falsi negativi;
- veri positivi;
- veri negativi;
- valore predittivo positivo;
- valore predittivo negativo;
- costo atteso;
- intervalli di incertezza.

Indicare sempre che si tratta di simulazioni basate sui tassi misurati.

### P58 — RQ6, stabilità dell'identità

Dove autorizzato utilizzare ECAPA-TDNN per misurare:

- coerenza intra-profilo;
- distanza inter-profilo;
- variabilità tra step;
- stabilità tra testi differenti;
- sensibilità alla lingua;
- variabilità tra realizzazioni;
- stabilità dopo trasformazioni acustiche;
- effetto del riferimento sintetico.

Utilizzare campioni di pari numerosità per i confronti.

Separare nettamente le analisi sulle identità sintetiche dalle analisi sui soggetti umani.

Pubblicare soltanto aggregati compatibili con i permessi.

### P59 — RQ7, analisi spettrale

Estendere l'analisi PSD e di occlusione alle nuove coorti.

Bande principali:

```text
0–1 kHz
1–2 kHz
2–4 kHz
4–8 kHz
```

Calcolare anche:

- spectral centroid;
- spectral roll-off;
- spectral flatness;
- spectral flux;
- rapporto armonico-rumore;
- energia relativa delle bande;
- contenuto ad alta frequenza;
- caratteristiche temporali delle pause.

Usare un pannello preregistrato di almeno 400 clip bilanciate, ridimensionabile sulla base del costo pilota.

Inserire controlli per:

- energia rimossa;
- fase;
- artefatti del filtro;
- loudness;
- banda disponibile dopo i codec.

Interpretare le occlusioni come misure di sensibilità dei detector. Evitare conclusioni causali più ampie di quelle sostenute dal disegno.

### P60 — RQ8, aggregazione di più registrazioni

Valutare:

```text
k = 1, 2, 3, 5, 10
```

Aggregatori:

- media;
- mediana;
- voto di maggioranza;
- media troncata;
- somma degli LLR con controllo della dipendenza.

Utilizzare gruppi di registrazioni appartenenti alla medesima identità quando questa informazione è verificata.

Non includere nella stessa aggregazione:

- realizzazioni duplicate;
- ricodifiche dello stesso master;
- ripetizioni artificialmente considerate indipendenti.

Riportare performance e incertezza in funzione del numero di registrazioni.

### P61 — Valutazione percettiva

La v2 ha preparato un foglio di 120 clip. Non risulta eseguita una valutazione umana completa.

Predisporre una nuova campagna di ascolto comprendente:

- almeno 120 clip;
- obiettivo 240;
- inglese e italiano bilanciati;
- autentici e sintetici;
- diversi generatori;
- audio pulito e degradato.

Realizzare una piccola interfaccia locale che mostri:

- pulsante di riproduzione;
- identificativo casuale;
- valutazione autenticità;
- valutazione naturalezza da 1 a 5;
- intelligibilità;
- confidenza;
- eventuali note.

Non mostrare nome del modello, etichetta o sorgente.

Prevedere:

- ordine randomizzato;
- controlli di attenzione;
- ripetizioni nascoste;
- consenso dei valutatori;
- controllo dell'accordo tra valutatori;
- confronto tra giudizio umano e detector.

Obiettivo minimo di tre valutazioni indipendenti per clip.

Qualora sia disponibile soltanto l'autore, produrre un audit percettivo individuale esplicitamente qualificato come tale.

Non simulare valutatori umani mediante LLM.

Qualsiasi coinvolgimento di terzi richiede autorizzazione e verifica dei diritti di ascolto.

---

## 19. Fase J — Miglioramento difensivo dei detector

**Budget 16 ore.**

### P62 — RQ9, complementarità degli errori

Per ogni coppia di detector calcolare:

- correlazione dei punteggi;
- correlazione degli errori;
- percentuale di errori condivisi;
- disaccordo;
- miglioramento teorico ottenibile;
- performance per canale;
- performance per generatore;
- performance per lingua.

Individuare quali detector forniscano informazioni complementari.

### P63 — Sistemi di fusione

Implementare quattro sistemi:

| Sistema | Metodo |
|---|---|
| F0 | Media uniforme degli score calibrati |
| F1 | Regressione logistica regolarizzata |
| F2 | Fusione con pesi vincolati non negativi |
| F3 | Fusione con informazioni acustiche di qualità disponibili in inferenza |

Addestrare esclusivamente sui dati di sviluppo autorizzati.

La selezione degli iperparametri dovrà utilizzare validazione incrociata raggruppata per parlante.

Se il campione D5 è insufficiente, utilizzare coorti storiche ammissibili per lo sviluppo, documentandone l'impiego prima del congelamento.

I dati D6, D8 e D9 rimarranno esclusi da:

- addestramento;
- scelta delle caratteristiche;
- tuning;
- selezione dei pesi;
- scelta delle soglie;
- selezione dei modelli.

### P64 — Nuova baseline difensiva leggera

Sviluppare una baseline locale denominata `TRACE-Fusion`.

Caratteristiche candidate:

- LLR calibrati dei detector;
- dispersione tra detector;
- indicatori di qualità audio;
- banda effettiva;
- informazioni sul rumore;
- clipping;
- indicatori di affidabilità della registrazione.

Evitare caratteristiche che costituiscono scorciatoie specifiche del dataset.

Confrontare il sistema con:

- miglior singolo detector selezionato su sviluppo;
- media uniforme;
- regressione logistica semplice;
- caso senza informazioni di canale.

Criteri di successo:

- riduzione di actDCF sui domini esterni;
- stabilità della calibrazione;
- controllo del peggior dominio;
- nessuna dipendenza da etichette non disponibili operativamente;
- costo computazionale documentato.

Pubblicare anche un eventuale risultato negativo.

### P65 — Incertezza e astensione

Introdurre una modalità in cui il sistema possa restituire:

```text
LIKELY_BONAFIDE
LIKELY_SYNTHETIC
INCONCLUSIVE
UNSUPPORTED_AUDIO
```

Calcolare curve rischio-copertura e tassi di astensione.

Il toolkit dovrà precisare che una classificazione automatica non costituisce prova definitiva dell'autenticità o falsità di una registrazione.

---

# PARTE VII — Riproducibilità, qualità e distribuzione

## 20. Fase K — Riproducibilità completa

**Budget 18 ore.**

### P66 — R1, ricostruzione dai punteggi

Preparare un pacchetto autosufficiente contenente, nei limiti delle autorizzazioni:

- punteggi;
- etichette;
- condizioni;
- coorti;
- identificatori pseudonimi necessari ai cluster;
- identificatori di prompt;
- relazioni tra gruppi;
- configurazioni;
- calibratori;
- seed;
- specifiche delle metriche;
- riferimenti numerici a precisione completa;
- codice di ricostruzione.

La verifica R1 dovrà funzionare:

- senza GPU;
- senza VoiceStudio;
- senza audio riservato;
- senza database originale;
- senza accesso alla rete, una volta installate le dipendenze.

Il programma dovrà verificare il numero atteso di celle e fallire esplicitamente se manca anche una cella obbligatoria.

Confrontare i valori prima dell'arrotondamento.

Tolleranze iniziali:

- EER ≤0,0001 punti percentuali;
- minDCF ≤0,00001;
- metriche deterministiche supplementari entro tolleranza numerica dichiarata;
- ricostruzione degli stessi verdetti statistici a seed fissato.

### P67 — R2, ripetizione dell'inferenza

Estendere le prove agli effettivi detector disponibili.

Target minimo:

- 128 file autorizzati;
- entrambe le classi, se distribuibili;
- entrambe le lingue;
- almeno quattro condizioni;
- tutti i detector storici;
- ogni nuovo detector ammesso.

Se l'audio autentico non è distribuibile, predisporre la procedura di acquisizione dalla fonte originale e verificare il relativo checksum.

Separare le tolleranze:

- stesso dispositivo e stessa precisione;
- CPU contro GPU;
- FP32 contro FP16;
- differenze di versione autorizzate.

Non dichiarare superata R2 quando uno dei modelli obbligatori è stato saltato.

### P68 — R3, replica statistica

Utilizzare D5 e D6 come nuova replica del protocollo controllato.

Per ogni ipotesi confrontare:

- effetto D0;
- effetto D2;
- effetto D6;
- intervalli di confidenza;
- direzione;
- rilevanza pratica;
- differenza tra effetti;
- eventuale eterogeneità.

La semplice sovrapposizione degli intervalli di confidenza non sarà sufficiente come prova di replica.

Calcolare direttamente gli intervalli sulla differenza tra gli effetti storici e nuovi, mantenendo distinti i casi di:

- replica coerente;
- replica parziale;
- differenza sostanziale;
- inconclusività;
- inversione dell'effetto.

### P69 — R4, replica da terzi

Preparare:

```text
REPLICATION_GUIDE.md
REPLICATION_CHECKLIST.md
REPLICATION_RESULTS_TEMPLATE.json
DISCREPANCY_TEMPLATE.md
KNOWN_DIFFERENCES.md
REVIEWER_QUICKSTART.md
```

Prevedere un'esecuzione semplificata:

```powershell
uv sync --frozen --extra dev
uv run tracespoof v3 reproduce --level R1 --offline
uv run tracespoof v3 verify --strict
```

Il replicatore dovrà poter documentare:

- sistema operativo;
- hardware;
- commit;
- ambiente;
- tempi;
- celle ricostruite;
- differenze;
- anomalie;
- indipendenza dall'autore.

La replica effettuata da un altro LLM sul medesimo PC potrà costituire una verifica tecnica interna. Rimarrà distinta dalla replica indipendente condotta da un soggetto esterno.

---

## 21. P70 — Test automatici e controllo qualità

Estendere la suite storica verso almeno 250 test significativi.

La quantità rappresenta un obiettivo organizzativo. La copertura dei rischi rimane il criterio di accettazione.

### 21.1 Matrice dei test

| Categoria | Casi obbligatori |
|---|---|
| Integrità | File mancanti, corrotti, modificati, duplicati |
| Isolamento | Stesso parlante, hash, testo, ricodifica, split |
| Regressione D4 | Individuazione dei 72 file e dei 7 parlanti |
| Diritti | Permessi mancanti, revocati, scaduti, incompatibili |
| Generazione | Retry, timeout, seed, cache e duplicati |
| QC | Silenzio, clipping, WER anomalo, lingua errata |
| DSP | SNR, offset, loudness, filtro, ritardo, bitrate |
| Statistica | Pareggi, classi assenti, separazione perfetta, inversione |
| Bootstrap | Abbinamento, cluster, ripetibilità, errore di primo tipo |
| Verdetti | Conferma, segno contrario, equivalenza, inconclusività |
| Calibrazione | Soglie bayesiane, polarità, drift |
| Budget | Pausa, sospensione, crash, intervalli simultanei |
| GPU | OOM, dimezzamento batch, fallback |
| Database | Transazioni, checkpoint, invalidazione |
| Pacchetti | File inattesi, informazioni personali, metadati sensibili |
| Riproducibilità | Ambiente pulito, input mancanti, esecuzione offline |
| Report | Coerenza tra JSON, CSV, figure, LaTeX e PDF |

### 21.2 Test di accettazione

Eseguire almeno:

```powershell
uv sync --frozen --extra dev
uv run pytest -q
uv run ruff check src tests
uv build
uv run tracespoof v3 verify --strict
uv run tracespoof v3 reproduce --level R1
uv run tracespoof v3 reproduce --level R2
uv run tracespoof v3 release --dry-run
```

Documentare separatamente eventuali esclusioni motivate per codice esterno incorporato.

Aggiungere CI per i test eseguibili senza dataset riservati e senza GPU.

La pubblicazione della configurazione CI e la sua eventuale esecuzione remota dovranno rispettare il vincolo economico e le autorizzazioni esterne.

---

## 22. P71 — Pacchetti di distribuzione

Preparare quattro livelli.

### TRACE-Spoof Toolkit 1.0.0

Contenuto:

- codice;
- CLI;
- configurazioni;
- test;
- documentazione;
- esempi;
- file di lock;
- adattatori per detector;
- script di acquisizione;
- licenze del software.

### TRACE-Spoof Reproducible 3.0

Contenuto:

- score autorizzati;
- manifest pseudonimizzati;
- dati necessari ai join;
- metriche;
- risultati statistici;
- calibratori esportabili;
- configurazioni;
- script CPU;
- dati sorgente delle figure;
- checksum.

### TRACE-Spoof Open 2.0

Obiettivo di costruzione di un vero corpus valutabile con entrambe le classi.

Target preferito:

- 200 autentici;
- 200 sintetici;
- inglese e italiano;
- condizioni pulite e degradate;
- più generatori;
- manifest;
- attribuzioni;
- licenze per singola risorsa.

Includere soltanto registrazioni la cui distribuzione sia effettivamente autorizzata.

Se manca una classe, etichettare correttamente il pacchetto come demo e fornire una procedura per ottenere la classe mancante dalla fonte originale.

### TRACE-Spoof Restricted

Archivio esclusivamente locale contenente, quando autorizzati:

- riferimenti vocali;
- registrazioni sensibili;
- documenti di consenso;
- profili;
- embedding;
- materiale di origine soggetto a restrizioni;
- metadati identificativi;
- inventario delle dipendenze.

Nessuna esportazione automatica.

### 22.1 Controllo dei pacchetti

Creare pacchetti nuovi in directory vuote per ciascuna versione.

Verificare effettivamente:

- nomi;
- estensioni;
- contenuto;
- colonne Parquet;
- chiavi JSON;
- metadati audio;
- percorsi assoluti;
- informazioni identificative;
- riferimenti biometrici;
- credenziali;
- licenze;
- diritti di ogni elemento;
- file inattesi;
- collegamenti simbolici;
- checksum.

Eliminare l'attuale associazione impropria dei campioni Open D1/D2 allo scope dei permessi D0.

Il controllo finale dovrà ricostruire il pacchetto attraverso una lista positiva di asset autorizzati.

---

# PARTE VIII — Paper e documentazione

## 23. Fase L — Produzione scientifica

**Budget 14 ore di calcolo.**

### P72 — Rassegna scientifica

Condurre una ricerca bibliografica aggiornata prima della chiusura del manoscritto.

Aree obbligatorie:

- ASVspoof 2019, 2021 e 5;
- ADD e benchmark multilingue;
- MLAAD;
- MULTISpoof;
- anti-spoofing cross-dataset;
- AASIST;
- RawNet2;
- SSL-AASIST;
- Wav2Vec2;
- WavLM;
- detector recenti compatibili con il progetto;
- neural audio codec;
- compressione telefonica;
- generalizzazione;
- calibrazione;
- spoofing su dati reali;
- identità sintetiche;
- consenso e governance;
- riproducibilità computazionale.

Per ogni riferimento registrare:

- titolo;
- autori;
- anno;
- DOI o identificativo;
- URL primario;
- affermazione supportata;
- differenze rispetto a TRACE-Spoof;
- sovrapposizioni dei dataset.

Verificare le citazioni individualmente.

Non utilizzare riferimenti bibliografici inventati o DOI ricostruiti per supposizione.

### P73 — Rapporto scientifico inglese

Produrre un manoscritto completo in LaTeX.

Titolo di lavoro:

**TRACE-Spoof 3.0 — A Reproducible Multilingual Benchmark for Speech Deepfake Detection Across Voice Genesis, Generators, Acoustic Channels and External Domains**

Struttura:

1. Abstract.
2. Introduction.
3. Research contributions.
4. Related work.
5. Historical benchmark and retrospective audit.
6. Corrections to TRACE-Spoof 2.0.
7. Research questions and hypotheses.
8. Ethics and data governance.
9. Dataset construction.
10. Speaker and prompt isolation.
11. Synthetic generation.
12. Detector architectures.
13. Acoustic channel simulation.
14. Quality assurance.
15. Statistical analysis plan.
16. Power analysis.
17. Confirmatory experiments.
18. Voice genesis.
19. Cross-generator evaluation.
20. External English validation.
21. External Italian validation.
22. Neural codecs and telephony.
23. Calibration and operational performance.
24. Spectral and identity analyses.
25. Defensive fusion.
26. Robustness and sensitivity.
27. Reproducibility.
28. Limitations.
29. Broader impact.
30. Conclusions.

Dimensione indicativa del rapporto completo: 35–55 pagine.

Produrre anche una versione editoriale condensata di circa 14–20 pagine, con dettagli estesi nel supplemento.

### P74 — Sintesi italiana

Preparare una sintesi di 8–12 pagine comprensibile anche senza consultare il codice.

Per ogni ipotesi e domanda di ricerca includere:

- domanda;
- motivazione;
- metodo;
- campione;
- risultato;
- effetto;
- intervallo di confidenza;
- significatività corretta;
- rilevanza pratica;
- limiti;
- replica;
- conclusione.

Includere una sezione dedicata a cosa sia cambiato rispetto alla versione 2.0.

### P75 — Supplemento tecnico

Produrre un supplemento di circa 30–60 pagine contenente:

- configurazioni;
- dettagli dei modelli;
- provenienza;
- procedure di selezione;
- matrici complete;
- curve supplementari;
- analisi di sensibilità;
- distribuzioni;
- costi;
- test statistici;
- procedure di verifica;
- risultati negativi;
- deviazioni dal protocollo.

### P76 — Figure

Preparare almeno le seguenti figure sostanziali.

| ID | Figura |
|---|---|
| F01 | Architettura completa del benchmark |
| F02 | Diagramma delle coorti |
| F03 | Flusso di selezione dei campioni |
| F04 | Matrice delle sovrapposizioni storiche |
| F05 | Correzione di D4 |
| F06 | Distribuzioni delle durate |
| F07 | Confondenti e baseline accessorie |
| F08 | WER e CER per lingua |
| F09 | Caratteristiche acustiche |
| F10 | Potenza statistica |
| F11 | EER per detector e condizione |
| F12 | minDCF e actDCF |
| F13 | Diffusion steps |
| F14 | Designed contro cloned |
| F15 | Distribuzioni dei punteggi |
| F16 | Interazioni rumore e codec |
| F17 | Robustezza relativa dei detector |
| F18 | Differenze inglese e italiano |
| F19 | Generalizzazione tra generatori |
| F20 | Validazione esterna |
| F21 | Codec neurali |
| F22 | Telefonia |
| F23 | Riverbero |
| F24 | Degradazioni combinate |
| F25 | Curve DET |
| F26 | Curve di calibrazione |
| F27 | Costi operativi per prevalenza |
| F28 | Analisi spettrale |
| F29 | Stabilità dell'identità |
| F30 | Variabilità tra realizzazioni |
| F31 | Aggregazione delle registrazioni |
| F32 | Correlazione degli errori |
| F33 | Fusione difensiva |
| F34 | Rischio e astensione |
| F35 | Accuratezza, tempo e memoria |
| F36 | Matrice finale delle evidenze |

Formati obbligatori:

- PDF vettoriale;
- SVG quando compatibile;
- PNG ad alta risoluzione;
- CSV dei dati sottostanti;
- manifest JSON.

Le figure dovranno essere:

- leggibili in scala di grigi;
- accessibili alle principali forme di daltonismo;
- prive di sovrapposizioni;
- dotate di unità;
- dotate di legenda;
- accompagnate dalle numerosità;
- accompagnate dagli intervalli di confidenza dove applicabili.

Nessuna figura dovrà contenere risultati numerici scritti manualmente nel generatore.

### P77 — Tabelle

Produrre circa 35–45 tabelle generate automaticamente da dati verificati, comprendendo almeno:

- inventario;
- provenienza;
- diritti;
- esclusioni;
- sovrapposizioni;
- bilanciamento;
- architetture;
- checkpoint;
- precisione;
- condizioni;
- QC;
- ASR;
- metriche;
- ipotesi;
- equivalenza;
- calibrazione;
- lingua;
- generatori;
- corpus esterni;
- codec;
- riverbero;
- identità;
- analisi forense;
- fusione;
- riproducibilità;
- budget;
- verdetti;
- correzioni v2;
- attività incomplete.

Ogni tabella dovrà esistere in formato LaTeX, CSV e Parquet.

### P78 — Verifica documentale e visiva

Compilare i documenti mediante Tectonic con bundle disponibile localmente.

Verificare:

- assenza di riferimenti mancanti;
- assenza di citazioni irrisolte;
- integrità delle formule;
- assenza di tabelle tagliate;
- assenza di elementi fuori pagina;
- leggibilità delle figure;
- numerazione consecutiva;
- corrispondenza tra testo e dati;
- coerenza tra rapporto inglese e sintesi italiana;
- accuratezza dei conteggi;
- coerenza delle conclusioni con i verdetti strutturati.

Renderizzare e ispezionare visivamente tutte le pagine.

Correggere gli errori alla fonte e ricompilare.

Aggiornare:

```text
README.md
CHANGELOG.md
CITATION.cff
CONTRIBUTING.md
SECURITY.md
docs/ETHICS.md
docs/LICENSES_MATRIX.md
docs/DATASET_CARD.md
docs/DETECTOR_CARDS.md
docs/REPRODUCIBILITY.md
docs/LIMITATIONS.md
```

Conservare le versioni storiche dei rapporti e aggiungere collegamenti espliciti alle rettifiche.

---

# PARTE IX — Pubblicazione, DOI e revisione indipendente

## 24. P79 — Preparazione della release

Versioni previste:

| Componente | Versione |
|---|---|
| Benchmark | 3.0 |
| Toolkit | 1.0.0 |
| Rapporto scientifico | 3.0 |
| Dataset Open | 2.0 |
| Pacchetto riproducibile | 3.0 |
| Protocollo | 3.0 |

Preparare localmente:

- changelog;
- tag;
- release notes;
- archivi;
- wheel;
- distribuzione sorgente;
- manifest;
- SHA-256;
- bibliografia;
- licenze;
- dichiarazioni di trattamento dati;
- documentazione della riproduzione;
- guida per i revisori.

Il numero di versione stabile del toolkit sarà assegnato soltanto al superamento delle verifiche pertinenti.

---

## 25. P80 — Deposito e DOI

Utilizzare prioritariamente Zenodo.

La [documentazione ufficiale di Zenodo](https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/) consente di prenotare un DOI prima della pubblicazione del record.

Procedura:

1. verificare i limiti correnti del servizio;
2. preparare i metadati;
3. distinguere software, dataset e rapporto;
4. verificare attribuzioni e licenze;
5. decidere la struttura dei record sulla base delle licenze applicabili;
6. richiedere autorizzazione prima della creazione o modifica di un deposito esterno;
7. prenotare il DOI;
8. aggiornare i riferimenti locali;
9. rigenerare gli archivi;
10. verificare nuovamente i checksum;
11. richiedere autorizzazione alla pubblicazione;
12. pubblicare;
13. verificare risoluzione del DOI e download dei file;
14. documentare le procedure di aggiornamento e rettifica.

Distinguere un DOI prenotato da un DOI effettivamente registrato e pubblico.

---

## 26. P81 — Replica indipendente

Predisporre una richiesta per ricercatori o revisori competenti in:

- speech processing;
- audio deepfake detection;
- biometria vocale;
- statistica applicata;
- riproducibilità.

La richiesta dovrà contenere:

- breve descrizione del progetto;
- obiettivo della replica;
- materiali disponibili;
- requisiti hardware;
- tempo stimato;
- procedura;
- modulo di restituzione;
- trattamento delle discrepanze.

Non inviare automaticamente alcun messaggio.

Obiettivi:

1. replica indipendente delle metriche CPU;
2. replica dell'inferenza su un sottoinsieme;
3. verifica dei risultati principali;
4. registrazione delle differenze;
5. risoluzione documentata delle anomalie;
6. eventuale replica completa del protocollo, se disponibile un collaboratore esterno.

Un singolo riscontro parziale dovrà essere qualificato come replica parziale.

---

## 27. P82 — Peer review

La sede candidata iniziale è **Transactions on Machine Learning Research — TMLR**, subordinatamente alla compatibilità del manoscritto, delle condizioni economiche e delle politiche vigenti al momento della sottomissione.

La [guida per gli autori](https://jmlr.org/tmlr/author-guide.html) richiede una presentazione anonima e fornisce indicazioni per i materiali supplementari. Le [politiche editoriali](https://www.jmlr.org/tmlr/editorial-policies.html) disciplinano originalità, responsabilità degli autori e utilizzo degli LLM.

Preparare:

- manoscritto conforme al template;
- versione anonimizzata;
- supplemento anonimizzato;
- codice senza percorsi personali;
- abstract;
- parole chiave;
- dichiarazione di originalità;
- dichiarazione sull'utilizzo di strumenti AI quando richiesta;
- dichiarazione sugli aspetti etici;
- dichiarazione sui dati;
- limiti;
- broader impact;
- informazioni sui conflitti di interesse.

Verificare prima della candidatura:

1. assenza di costi obbligatori;
2. compatibilità con eventuali preprint;
3. condizioni di anonimizzazione;
4. novità del contributo;
5. requisiti relativi ai partecipanti umani;
6. obblighi di disclosure;
7. condizioni sui dati e sulle licenze;
8. eventuali incompatibilità con pubblicazioni precedenti.

L'autore umano dovrà verificare e assumersi la responsabilità del contenuto scientifico.

Preparare inoltre un modello di risposta ai revisori contenente:

```text
Reviewer ID
Comment ID
Original comment
Assessment
Response
Action taken
Experiment reference
Manuscript location
Remaining limitation
```

L'invio effettivo e ogni comunicazione esterna richiederanno autorizzazione specifica.

L'accettazione editoriale non è garantibile attraverso il solo lavoro di implementazione.

---

# PARTE X — Criteri finali di completamento

## 28. Livelli di maturità

Mantenere la distinzione storica tra validazione e pubblicazione, introducendo una valutazione più granulare.

| Livello | Condizione necessaria |
|---|---|
| L1 | Baseline storica riproducibile |
| L2 | Audit metodologico completato e rettifiche documentate |
| L3 | Nuova replica prospettica con protocollo congelato |
| L4 | Generalizzazione verificata tra generatori e corpus esterni disgiunti |
| L5 | Pubblicazione versionata e replica indipendente documentata |
| L6 | Peer review completata e pubblicazione scientifica accettata |

Questi livelli sono una classificazione interna del progetto.

Alla luce delle sovrapposizioni scoperte, lo stato storico L4 dovrà essere riesaminato fino alla nuova validazione di D4, D8 e D9.

## 29. Definizione di completamento tecnico

La versione 3.0 potrà essere dichiarata tecnicamente completa quando:

- [ ] D0–D4 originali risultano preservate.
- [ ] Le criticità v2 risultano documentate.
- [ ] Le 72 duplicazioni e i 7 parlanti condivisi sono riconosciuti dai test.
- [ ] Le nuove coorti superano i controlli di isolamento.
- [ ] I detector sono identificati correttamente.
- [ ] I parametri effettivi sono verificabili.
- [ ] Le licenze applicabili sono documentate.
- [ ] La procedura H2 con dataset autorizzati è implementata.
- [ ] La disponibilità delle voci autorizzate è verificata.
- [ ] H2 è eseguita nella massima estensione consentita dalle evidenze disponibili.
- [ ] Il nuovo protocollo è preregistrato.
- [ ] La potenza è stimata con procedure coerenti con l'analisi finale.
- [ ] La replica prospettica è completata.
- [ ] I confondenti sono analizzati.
- [ ] I confronti acustici sono realmente abbinati.
- [ ] La validazione esterna inglese è ricostruita.
- [ ] La validazione esterna italiana è tentata attraverso tutte le fonti ammissibili e completata se disponibili.
- [ ] I nuovi codec sono valutati.
- [ ] Il riverbero è valutato.
- [ ] La telefonia è valutata.
- [ ] Le ripetizioni deterministiche e stocastiche sono distinte.
- [ ] H1–H4 e RQ5–RQ9 hanno risultati o motivazioni esplicite di indisponibilità.
- [ ] La calibrazione è verificata.
- [ ] La fusione difensiva è valutata su test indipendenti.
- [ ] La suite automatica supera i controlli obbligatori.
- [ ] La riproduzione CPU funziona fuori dall'ambiente di sviluppo.
- [ ] I pacchetti sono verificati attraverso i contenuti effettivi.
- [ ] Il rapporto inglese è compilato e controllato.
- [ ] La sintesi italiana è compilata e controllata.
- [ ] Il supplemento tecnico è compilato e controllato.
- [ ] Il budget attivo è rendicontato.
- [ ] Le attività bloccate sono esplicitamente elencate.
- [ ] I materiali per deposito, replica e peer review sono pronti.

I gate scientifici delle singole attività bloccate rimarranno `BLOCKED` o `PARTIAL`. La disponibilità di una procedura implementata non equivale alla disponibilità del risultato sperimentale.

---

## 30. Istruzioni operative finali per l'LLM esecutore

L'LLM incaricato di implementare questo piano dovrà:

1. Leggere integralmente il piano prima di modificare il repository.
2. Usare questo file `PLAN_V3.md` come riferimento per l’esecuzione, conservando il piano originale.
3. Creare un registro `STATUS_V3.md` aggiornato a ogni checkpoint.
4. Ispezionare le istruzioni locali del progetto.
5. Verificare lo stato Git e preservare le modifiche preesistenti.
6. Creare il branch dedicato.
7. Implementare prima l'infrastruttura di tracciamento e di budget.
8. Completare l'audit P21–P25 prima di effettuare nuove campagne estese.
9. Avviare tempestivamente la verifica delle fonti per H2 e dell'italiano esterno.
10. Eseguire i piloti prima di dimensionare la produzione.
11. Congelare il disegno sperimentale prima di osservare gli esiti dei nuovi test.
12. Implementare una pipeline alla volta e verificarne il gate.
13. Salvare l'avanzamento frequentemente.
14. Riprendere automaticamente dopo interruzioni verificabili.
15. Proseguire con le attività indipendenti quando una fonte risulta bloccata.
16. Non sostituire un risultato sperimentale con una stima senza dichiararlo.
17. Non inventare consensi, misure, licenze o risultati.
18. Non modificare la numerosità in funzione della significatività osservata.
19. Non scegliere retrospettivamente le sole condizioni favorevoli.
20. Non riaddestrare sui dati di conferma.
21. Non dichiarare una replica indipendente prima dell'esecuzione da parte di terzi.
22. Non produrre pubblicazioni esterne senza autorizzazione.
23. Utilizzare le risorse residue per rafforzare le analisi già validate.
24. Fermarsi al raggiungimento del limite delle 336 ore attive.
25. Consegnare un inventario conclusivo che distingua ciò che è stato eseguito, verificato, smentito, bloccato e lasciato aperto.

A ogni checkpoint produrre almeno:

```text
Fase corrente
Pipeline corrente
Gate appena completato
Ore attive consumate
Ore attive residue
Spazio libero
VRAM massima utilizzata
Master completati
Trial completati
Score completati
Errori
Anomalie scientifiche
Autorizzazioni mancanti
Attività indipendenti disponibili
Prossima operazione
Comando esatto di ripresa
```

---

## 31. Risultato finale atteso

L'obiettivo della versione 3.0 è ottenere un benchmark capace di stabilire, con limiti quantitativi verificabili:

- quanto conti il generatore;
- quanto contino i diffusion steps;
- quanto conti l'origine dell'identità vocale;
- quanto incidano lingua e dominio;
- quanto incidano compressione, riverbero, rumore e telefonia;
- quanto siano affidabili i detector a soglie operative;
- quanto generalizzino verso dati esterni realmente indipendenti;
- quanto siano complementari;
- se una fusione difensiva leggera possa migliorare l'affidabilità complessiva;
- quanto siano stabili i risultati al variare delle condizioni di campionamento e valutazione.

Il risultato più importante sarà un insieme di conclusioni che un altro ricercatore possa controllare, riprodurre, contestare e possibilmente confermare.

**Il traguardo locale è una TRACE-Spoof 3.0 scientificamente consolidata e pronta per una pubblicazione reale. Il traguardo successivo è una release con DOI, replica indipendente documentata e peer review completata.**

Le autorizzazioni dei dataset, l'accesso a MLAAD, la disponibilità dei revisori e la decisione editoriale costituiscono dipendenze esterne. Dovranno essere affrontate esplicitamente, senza trasformarle in risultati già conseguiti.
