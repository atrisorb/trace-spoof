# TRACE-Spoof 2.0 — Piano operativo per l'implementazione

17 dicembre 2026 · Baseline Git 0435c03 · Stato pianificato, da implementare

Consegna operativa condensata dal piano discusso con Adriano. Leggere anche plan.md per il protocollo originale e README.md per lo stato di P0–P7. Per v2 seguire questo piano e preservare la riproducibilità di v1.

## 1. Mandato e vincoli concordati

Produrre rapporto scientifico pubblico in inglese, sintesi in italiano, supplemento, toolkit riproducibile e corpus audio scaricabile limitato ai materiali esplicitamente autorizzati. Nessuna sede editoriale obbligatoria. Separare risultati confermati, contrari, praticamente equivalenti, inconcludenti, esplorativi, non identificabili e non verificati. Non cercare significatività a posteriori.

- Solo PC locale, GTX 1650 4 GiB, Python 3.12 e uv.lock. Nessun cloud a pagamento. Massimo 336 ore cumulative attive anche non consecutive, riserva inclusa. Contare download attivi, retry e fallimenti, escludere pause e sospensione, non sommare processi simultanei. Salvare ogni minuto, verificare residuo prima di ogni lotto e arrestare entro il limite.
- Al massimo 160 GiB aggiuntivi, mantenere almeno 40 GiB liberi su F:. Misurare risorse prima di partire. Un solo carico GPU per volta. Batch iniziali AASIST e RawNet2 FP32 8, XLS-R FP16 8, WavLM FP16 12, ECAPA 4, ASR 1. Dimezzare su OOM, limitare retry, sospendere per errori persistenti.
- Al momento sono documentate solo licenze pubbliche. Non dichiarare automaticamente speaker_permission. Verificare anche i materiali storici. Separare diritti di analisi, trasformazione, generazione, redistribuzione ed embedding con fonte, evidenza, stato e restrizioni. Non assumere consenso individuale dalla sola CC BY. Verificare condizioni dei pesi e delle tracce CC BY-SA separatamente. Se mancano permessi per nuovi cloni a fine pilota, proseguire senza, delimitare H2 e pubblicare il sottoinsieme autorizzato. Non diffondere consensi, profili biometrici, registrazioni di riferimento o metadati personali.
- Preparare pacchetti locali. Chiedere autorizzazione specifica prima di deposito, pubblicazione, contatto con terzi o push esterni. Mai dichiarare peer review, DOI o replica da terzi senza evidenza.

## 2. Architettura, coorti e ripresa

Preservare D0 e P0–P7. Snapshot coerente in sola lettura della baseline, nuovi percorsi e schema separati. D0 è esplorativa, D1 serve per sviluppo, polarità, soglie e calibrazione, D2 è la conferma prospettica, D3 il secondo generatore, D4 il corpus esterno. Isolare identità, profili derivati, registrazioni, testi e duplicati ricodificati tra sviluppo e test. D3 può riutilizzare testi D2 dichiarando l'abbinamento.

Aggiungere al CLI tracespoof il gruppo research con inspect, audit --cohort D0, estimate --budget-hours 336, power, run --phase 1|2|3, status, pause, resume, verify, report, reproduce --from-scores, release --dry-run e release --package. Rendere ogni pipeline simulabile, verificabile e riprendibile. Dashboard locale con ore attive/residue, stima, riserva, avanzamento, gate, anomalie, diritti, VRAM, disco, checkpoint e prossima operazione. Nascondere confronti D2 durante la produzione.

DuckDB per research_runs, cohorts, participants, permissions, source_assets, generation_runs, audio_quality, channel_transforms, detector_runs, calibration_runs, statistical_tests, resource_usage, release_assets. ID derivati da coorte, hash sorgente, parametri e versione. Scritture atomiche, hash prima del riuso, quarantena degli incompleti. Ogni P8–P20 produce gate G corrispondente, JSON, Markdown, tempi, anomalie e ID esecuzione. Stati PASSED, FAILED, PARTIAL, BLOCKED, NOT_APPLICABLE. Mai superare un gate per un controllo saltato.

## 3. Fase 1 — Esaurire D0, massimo 52 ore

### P8 — Audit, 3 h

Congelare commit, manifest, configurazioni, versioni, checkpoint, seed, ambiente, risultati e G0–G7. Verificare SHA-256, decodifica, valori finiti, duplicati, enrollment disgiunto e completezza dei join. Attesi 20 parlanti (10 EN, 10 IT), 20 profili Phantom, 500 testi, 500 autentici, 1.500 cloni e 1.500 progettati. Ogni testo ha 7 master × 7 condizioni × 4 detector = 196 score. Totali 24.500 trial, 98.000 score, 24.500 analisi acustiche, 11.200 occlusioni su 700 clip C0 e 3.500 embedding ECAPA. Non sovrascrivere D0.

### P9 — Qualità, 8 h

G2 storico riporta 0 campioni ASR. Trascrivere tutti i master autorizzati con faster-whisper small locale, GPU compatibile o CPU INT8. Normalizzare Unicode, numeri, punteggiatura e apostrofi senza perdere originali. Conservare trascrizioni, lingua, sostituzioni, inserimenti, cancellazioni, WER e CER. Fasce WER ≤10%, 10–20%, 20–40%, >40% come segnalazioni, non esclusioni automatiche. Prevedere verifica percettiva stratificata di 120 clip o dichiararne assenza. Misurare durata, RMS, loudness, picchi, clipping, silenzi, attività, F0, velocità, bande e ripetizioni. Confrontare tutti i validi e sottoinsieme QC, mai selezionare sugli esiti dei detector.

### P10 — Metriche, 5 h

Verificare indipendentemente ROCCH-EER, EER empirico, ROC-AUC, minDCF, actDCF, FAR, FRR, Cllr, minCllr, perdita di calibrazione e Brier a prior dichiarato. Raggruppare pareggi, accettare score >= soglia e dimostrare che actDCF alla soglia ottima coincide con minDCF. Classi mancanti producono metriche non definite. Separare logit grezzi e LLR calibrati. Confrontare FP16/FP32 su almeno 280 file stratificati per modello SSL, oppure sottoinsieme CPU documentato. Revisione se scarto >1 pp EER o >0,02 minDCF. Registrare differenze dalla baseline.

### P11 — Statistica, 6 h

Bootstrap gerarchico stratificato per lingua e ove possibile genere. Ricampionare insieme parlante, profilo Phantom associato, frasi, fonti, step, condizioni e detector. Preservare abbinamenti anche nel secondo livello per frase. 2.000 repliche preliminari, almeno 10.000 finali. IC 95%, Holm familiare 0,05 per primari, FDR per esplorativi. Validare test centrati sotto il nullo, permutazioni solo se scambiabili. Equivalenza con margini preregistrati. Effetti minimi iniziali EER 3 pp, FAR/FRR 5 pp, DCF 0,05, Cllr 0,05 bit, coseno e AUC 0,03. Sono scelte progettuali da sottoporre a sensibilità.

- H1. Su C0 testare 8→16, 16→32, 8→32, pendenza log2 e monotonicità congiunta. Confrontare direttamente sensibilità media raw contro SSL. C2/C4b secondari, interazioni origine, lingua, durata e qualità. Non generalizzare oltre i checkpoint.
- H2. Confrontare progettati e cloni a testi abbinati, stesse autentiche e calibratore D1 condiviso. Distribuzioni, quantili, distanza Wasserstein, effetti standardizzati, EER, Cllr, minCllr, perdita, FAR e actDCF. Modelli misti per gruppo e frase, interazioni detector, step, lingua, canale e durata. Controllare stile e profili atipici.
- H3. Per ogni metrica calcolare I = M(C4b) − M(C2) − M(C3b) + M(C0), poi variante a 15 dB con C4a/C3a. Primari EER e minDCF a 5 dB. Secondari actDCF, FAR, FRR e Cllr. Verificare saturazione e scala degli effetti. C1 e C2 differiscono anche per modalità codec.
- H4. Sei confronti appaiati, prioritari WavLM contro ciascun altro detector nelle C3/C4. Separare errore assoluto, degrado da C0 e interazione IT−EN tra modelli. Non attribuire causalità al pretraining.
- RQ5. Confrontare soglia ottima teorica, soglia pulita bloccata e calibrazione multicanale D1. Curve DET, affidabilità e simulazioni su 10.000 casi a prevalenza ipotetica 0,1%, 1%, 5%, 10%, 50%.
- RQ6. ECAPA intra/inter profilo, centroidi, stabilità e fedeltà a pari numerosità, separando testi ripetuti. Distanza rispetto al campione umano disponibile.
- RQ7. PSD e occlusione nelle bande 0–1, 1–2, 2–4, 4–8 kHz, anche su sottoinsieme degradato. Controllare energia, filtri e loudness.
- RQ8. Aggregazione di 1, 2, 3, 5, 10 registrazioni per profilo tramite media, mediana, maggioranza definite in sviluppo.
- RQ9. Correlazione e complementarità degli errori, eventuale fusione difensiva congelata su D1.

### P12 — Confondenti, 10 h segmentazione e 12 h DSP

Durate autentiche EN 3,505–9,485 s e IT 10,010–14,970 s su corpus diversi. Non isolare causalmente la lingua in D0. Ripetere con finestra centrale uniforme sui 390 gruppi completi >=4,0375 s. Confrontare padding, singola finestra fino a 4,5 s e tre finestre, incluse posizioni separate. Analizzare WER e durata anche come mediatori. Stessa traccia per 500 gruppi ma offset comune per 0. Su 100 testi bilanciati rigenerare solo condizioni rumorose con offset comune scelto sulla durata massima. Misurare SNR indipendente, loudness finale, picchi, bitrate e ritardo. Verificare P.56 prima di dichiarare conformità. Sensibilità escludendo un parlante o un background alla volta, separare DEMAND e video.

### P13 — Potenza, 8 h

Simulare 32/48/64/80/96 nuovi parlanti con 8/12/16 frasi e 112/128 con 8/12, con e senza nuovi cloni. Valutare sulla sola quota D2. Preservare gerarchia e correlazioni, simulare nullo, effetti minimi e varianze conservative. 1.000 simulazioni per configurazione, 5.000 per finaliste. Preferire potenza 90%, obiettivo minimo 80% sui primari, controllo falsi positivi e più identità indipendenti. Se irraggiungibile mostrare effetti minimi rilevabili. Pubblicare curve costo/precisione, potenza e incertezza.

## 4. Fase 2 — Ampliare e confermare, massimo 174 ore

### P14 — Selezione, pilota e congelamento, 10 h

Obiettivo modificabile da P13 di 80 nuovi parlanti × 12 frasi (40 EN, 40 IT), D1 16 e D2 64 bilanciati per lingua. D0 porta il totale a 100 ma resta escluso dalla conferma. Cercare Multilingual LibriSpeech per entrambe le lingue con streaming selettivo e verifica diritti. In caso di insufficienza, usare fonti comparabili autorizzate e modellare la provenienza. Preferire 10–14 s o altro intervallo comune fissato prima di D2. Singola voce, trascrizioni affidabili, qualità e identità verificate. Bilanciare metadati di genere, durata, intensità, qualità, parole, fonetica e velocità. Obiettivo differenze standardizzate sotto 0,10, documentare eccezioni.

Pilota D1 su 8 parlanti bilanciati × 4 frasi, tutte le categorie consentite, step e condizioni, quattro detector. Scenario completo 224 master, 1.568 trial, 6.272 score. Cronometrare media e p90 per categoria, VRAM, errori, retry, spazio, WER e ripresa. Baseline 47,4 h cumulate di sintesi e 11,8 h di inferenza, non garanzia di durata futura. Applicare margine 20% alle stime pilota e scegliere il disegno sostenibile più preciso.

Prima di osservare D2, congelare protocollo umano e machine-readable con ipotesi e conoscenze D0, contrasti, soglie, campione, esclusioni, gestione mancanti, calibrazione, test, correzioni, arresti, budget, hash, criteri di replica e analisi esplorative. OSF se autorizzato, altrimenti commit e tag come congelamento interno. Documentare deviazioni.

### P15 — Produzione 106 h, DSP/QC 8 h, inferenza 32 h, forensica 10 h

Ordine obbligatorio per i nuovi dati. Accertare diritti e identità, assegnare coorti, verificare testi ed enrollment, generare solo materiale autorizzato, controllare ASR e qualità, applicare sette condizioni simmetriche, eseguire quattro detector, controllare completezza. Stessi offset, SNR, normalizzazione, frequenza, picchi e segmentazione per gruppo. Registrare backend, revisione e seed se realmente supportato. Seconda realizzazione sul 5% dei testi per stimare variabilità, conteggiata a parte nel budget.

- A con permessi. 960 autentici + 2.880 cloni + 2.880 Phantom a 8/16/32 step = 6.720 master, 47.040 trial, 188.160 score nuovi prima delle repliche.
- B senza nuovi cloni. 960 autentici + 2.880 Phantom autorizzati = 3.840 master, 26.880 trial, 107.520 score. H2 limitata allo storico utilizzabile. Reinvestire risparmi prima del congelamento in parlanti indipendenti, corpus esterno e repliche. Mai aggiustare N a esiti osservati.

### P16 — Conferma 8 h

Sbloccare D2 solo dopo chiusura QC. Per ogni ipotesi riportare popolazione, previsione, effetti D0 e D2, IC, p grezzo e corretto, equivalenza, potenza pianificata, limiti e verdetto. Qualunque analisi suggerita da D2 è esplorativa.

## 5. Fase 3 — Validazione indipendente, massimo 52 ore

### P17 — Secondo motore D3, 8 h pilota + 14 h produzione e inferenza

Supertonic 3 ONNX CPU con preset autorizzati. Se incompatibile, pilota Chatterbox Multilingual solo se compatibile con risorse e autorizzazioni. Se impossibile documentare e proseguire con D4. Selezione prima di esaminare score. 320 testi D2 bilanciati EN/IT, stili distribuiti uniformemente, configurazione ufficiale fissata, due realizzazioni se realmente variabili. Massimo 640 master sintetici, 4.480 trial e 17.920 score, autentici D2 abbinati. Non equiparare le iterazioni tra generatori. Confrontare canali, calibrazione, lingua, identità e robustezza senza riaddestrare né ricalibrare sul test.

### P18 — Corpus esterno D4, 6 h acquisizione + 16 h inferenza

Verificare idoneità d'uso e trasformazione di MLAAD e autentici M-AILABS corrispondenti. Target 500 autentici e 500 sintetici per lingua, altrimenti massimo bilanciato disponibile. Favorire diversità di parlanti e generatori. Per detector verificare training e sovrapposizioni, classificare indipendenza documentata, plausibile, sovrapposizione nota o ignota. Valutare originale, normalizzato, C2, C3b e C4b se consentito. Non chiamare pulito audio già compresso.

### Generalizzazione, 8 h

Confrontare ranking, prestazioni, degrado, calibrazione bloccata e variazioni per lingua, generatore e parlante. Rispettare dipendenze reali. Matrice H1–H4 e RQ5–RQ9 per D0, D2, D3, D4 con verdetto, incertezze e limiti. Classificare stabilità rispetto a QC, finestre, precisione, offset, singoli parlanti e ambienti, pesi, soglie, coorti, generatori e corpus.

## 6. Finalizzazione, 16 ore e riserva di 42 ore

### P19 — Riproduzione 6 h

Ambiente pulito con uv sync --frozen --extra dev. R1 riprodurre da score autorizzati su CPU senza VoiceStudio o GPU. R2 ripetere inferenza su audio distribuibile e checkpoint recuperabili. R3 replicare protocollo distinguendo identità numerica da replica statistica. R4 preparare demo minima, comando, guida e modulo discrepanze per terzi. Se disponibili revisori esterni documentare effettiva esecuzione. Non confondere validazione esterna dei dati con replica indipendente del codice.

### P20 — Rapporto 4 h di calcolo e packaging 6 h

- Rapporto EN indicativamente 25–40 pagine, supplemento 20–50, sintesi IT 5–8. Rassegna aggiornata con fonti primarie e DOI, disegno, provenienza, metodi, statistica, QC, conferma, validazione, sensibilità, etica, limiti e riproducibilità. Scheda italiana per domanda con risposta, effetto, IC, numerosità, replica, applicabilità e questioni aperte.
- Circa 18 figure su architettura, coorti, durate, WER, EER, minDCF, step, origine, interazioni, lingua, DET, soglie, calibrazione, spettro, identità, potenza, generalizzazione e sintesi. PDF vettoriali e PNG, accessibili anche in scala di grigi, legenda, unità, numerosità, IC e dati collegati. Niente conteggi fissi.
- Circa 22 tabelle LaTeX, CSV e Parquet su corpus, diritti, coorti, detector, configurazioni, QC, metriche, H1–H4, lingua, ECAPA, repliche, sensibilità, costi, riproducibilità e verdetti. Tutti i valori generati dai risultati.
- Aggiornare README, plan.md, CITATION.cff, changelog, guida contributi, sicurezza, licenze separate, etica, riproducibilità, dataset card, schede detector e limitazioni. Versioni proposte benchmark 2.0, toolkit 1.0.0, rapporto 2.0 e Open 1.0.
- Open solo audio esplicitamente autorizzato con hash, diritti, attribuzioni e metadati pseudonimizzati. Valutare separatamente il corpus scaricabile. Se manca una classe, etichettarlo come demo. Reproducible con score consentiti, aggregati, codice e configurazioni. Restricted resta locale. Preparare deposito GitHub e Zenodo con DOI solo dopo autorizzazione, procedura segnalazioni e rimozione.

### Test di accettazione

Estendere i 30 test storici verso almeno 100 casi, dando priorità alla copertura dei rischi. Verificare hash e duplicati, revoche e licenze mancanti, nessun dato riservato nel pacchetto, isolamento coorti, SNR indipendente, offset, clipping, finestre, pareggi, separazione perfetta, inversione, dati mancanti, valori estremi e classi sbilanciate, bootstrap appaiato, falsi positivi simulati, equivalenza, interazioni note, timeout, OOM, disco, budget, ripartenza e riproduzione CPU. Eseguire pytest, Ruff, build, compilazione TeX e controllo visivo, riferimenti, manifest e coerenza numerica. Pubblicare elenco preciso dei controlli falliti o non effettuati.

### Controllo del budget

Checkpoint cumulativi 52 h D0, 120 h aggiornare stime, 200 h salvaguardare fase 3, 226 h D2, 278 h D3/D4, 294 h finalizzazione. Riserva 42 h. A 320 h niente nuovi esperimenti estesi, a 336 h arresto. Ridurre prima esplorative, occlusioni, repliche, frasi, corpus esterno e infine coorte secondo regole prefissate e senza guardare gli esiti. Preservare integrità, diritti, analisi primarie, separazione, validazione e documentazione.

Livelli di completamento L1 baseline riprodotta, L2 analisi storica completa, L3 conferma prospettica, L4 validazione tra generatori e corpus, L5 pubblicazione versionata e replica di terzi. Obiettivo L4 e predisposizione L5. Rilasciare comunque il risultato autorizzato con limiti espliciti in caso di blocchi.

## Riferimenti iniziali da verificare alla release

- https://creativecommons.org/licenses/by/4.0/legalcode
- https://creativecommons.org/licenses/by-sa/3.0/ e https://creativecommons.org/licenses/by-sa/4.0/
- https://huggingface.co/k2-fsa/OmniVoice
- https://www.openslr.org/94
- https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf
- https://www.itu.int/rec/T-REC-P.56/en
- https://huggingface.co/Supertone/supertonic-3 e https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE
- https://huggingface.co/ResembleAI/chatterbox
- https://huggingface.co/datasets/mueller91/MLAAD
- https://www.cos.io/initiatives/prereg
- https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/
