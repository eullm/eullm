# Fast Lane 1400: diario dell'infrastruttura

Quello che Leonardo ci ha dato e non dato, giorno per giorno, per la parte
del report finale sull'infrastruttura (`fastlane-plan.md`, "Report finale").
Solo fatti misurati, con la fonte di ciascuno. Nessun utente o progetto
terzo viene nominato: si descrive l'effetto sulla macchina, non chi l'ha
causato.

Le serie automatiche da cui si ricavano i numeri:
* **attese in coda**: `sbatch_queue_stats.slurm`, ogni 3 ore
  (`$WORK/eullm_runs/queue-stats/`), e le prove di forma
  (`fastlane_probe.sh`, rapporti in `$WORK/eullm_runs/fastlane-probe/<data>/report.md`);
* **carico dei nodi di login**: una riga a ogni nostro accesso e a ogni
  `carico` (`login.sh`, `$WORK/eullm_runs/login-load.tsv`);
* **ore spese e job morti**: `sacct`.

## 3 novembre 2026: primo giorno

Prova di forma alle 11:04 (`fastlane-probe/`, prima corsa):
* job da 3 GPU di 2-24 ore partiti in 13-20 s;
* un nodo intero per 2 ore in 7 minuti, 4 nodi per 2 ore in 29 minuti;
* due job da 4 nodi insieme (16 + 16 GPU) partiti 98 s dopo l'invio;
* nodi interi da 8-24 ore e da 2, 4 o 8 nodi: partiti dopo 105-114 minuti.

## 4 novembre 2026

**Mattina, la coda piena.** 7.025 job in attesa su `boost_usr_prod`, nessun
nodo libero (3.054 allocati, 207 misti). La nostra priorità (144.400) era
sopra il 90° percentile della coda (143.054), eppure i job da 2-3 GPU,
anche di un'ora, non avevano una partenza prevista. Quelli da 1 GPU fino a
4 ore partivano in 16-24 s. A decidere è la durata del job più che la
priorità: lo scheduler fa entrare negli spazi liberi solo i job che
finiscono prima della partenza già riservata ai job davanti (backfill). Nel
corso della giornata i job da 3 GPU sono comunque partiti, dopo ore
(`sacct`: 7:58, 14:07, 16:04, 18:01).

**Pomeriggio, il fermo.** Login e storage non rispondono (avviso HPC-News
di CINECA "Leonardo: login and storage access disruption"):
* `git`, `ls` e `tail` su `/leonardo_work` restano bloccati e non
  rispondono a Ctrl-C;
* una nuova sessione ssh, anche con `bash --noprofile --norc`, non arriva al
  prompt, perché si ferma sulla `$HOME`;
* dopo il ritorno, `git pull` fallisce una volta per una libreria di
  `/leonardo/prod` non trovata;
* alle 18:01, alla ripartenza, tutte le nostre prove in attesa da 3 GPU
  (2-8 ore) partono insieme.

**Sera, dopo il ritorno.** Una nuova prova di forma, inviata alle 20:37
(`fastlane-probe/20261104_2037/report.md`, `sacct`):

| forma | QOS | partita dopo |
|---|---|---|
| 1 GPU, 2 h | normal | 21 s |
| 3 GPU, 2 h | normal | 10 min |
| 3 GPU, 4 h e 8 h | normal | 29-30 min |
| 3 GPU, 24 h | normal e `lprod` | 50 min |
| 4 nodi × 4 GPU, 30 min, due insieme (16 + 16) | normal | 2 e 5 min |
| nodi interi: 1, 2, 4, 8 nodi; 2, 8, 24 h | normal e `lprod` | 9 h 28 min - 10 h 16 min |
| `bprod` | — | rifiutato: vale solo da 65 nodi in su |

Tutti i job da nodi interi sono partiti fra le 6:05 e le 6:54 del 5
novembre, insieme, qualunque fosse il numero di nodi o la durata: la
macchina si è liberata in quell'ora, non a poco a poco. Per il lavoro su
più nodi vuol dire che un job inviato la sera gira la mattina dopo.

**I nodi di login, 21:18-21:23** (`top` su due nodi di login di Leonardo,
confrontati nello stesso momento con quelli di JUPITER e di LUMI):

| | Leonardo | JUPITER | LUMI |
|---|---|---|---|
| utenti sul nodo | 110-116 | 9 | 69 |
| carico (1 min) | 76-96 | 9,3 | 1,3 |
| CPU inattiva | 48-66% | 85,5% | 99,2% |
| CPU in attesa del disco (`wa`) | 16-27% | 0% | 0% |
| swap | 4 GB su 4, tutto usato | nessuno | nessuno |

Il carico di Leonardo non viene dalle CPU, che sono per metà ferme, ma dai
processi in attesa dello storage (stato `D`), che nel carico Linux contano.
Sul nodo giravano anche lavori che di solito si fanno altrove:
* il server di un gestore di flussi di lavoro, con decine di processi
  Python brevi lanciati di continuo che leggono e scrivono sul `$WORK`, e
  un processo di controllo che chiama `ps` ogni pochi secondi;
* server remoti di editor con il loro analizzatore di codice;
* sincronizzazioni di log di addestramento verso un servizio esterno;
* il calcolo del checksum di un modello intero.

Alle 21:28, il carico di ogni nodo di login (`uptime`, dal nostro PC):

| login01 | login02 | login05 | login07 |
|---:|---:|---:|---:|
| 31,5 | 71,4 | non risponde | 29,6 |

Il nodo dove gira il server del gestore di flussi di lavoro ha più del
doppio del carico degli altri due che rispondono. Alle 21:33 login07 aveva
88 utenti, carico 20,8, CPU inattiva all'83% e attesa del disco allo 0,1%:
lo storage a quell'ora rispondeva, e il 16-27% di `wa` di login02 era di
quel nodo, non di tutta la macchina. Per lavorare si sceglie
il login meno carico (`ssh <utente>@login07-ext.leonardo.cineca.it`)
invece del nome generico, che assegna un nodo a caso.

I thread di rete e di scarico verso Lustre (`kiblnd_*`,
`flush-lhomefs`, `flush-larchive`) erano tra i primi per CPU. Per noi
l'effetto è un login lento a ogni comando che tocca il disco. Il calcolo
non ne risente: la stessa sera le prove di A2-mini sui nodi GPU andavano
alla velocità attesa (4.170 token/s su un'A100).

## 5 novembre 2026

* Verso le 17:30 un `sbatch` risponde `Socket timed out on send/recv
  operation`, ma il job risulta in coda: con quell'errore si controlla con
  `squeue` prima di inviare di nuovo, o si fa un doppione.

## 1 dicembre 2026: dieci lavori seriali, e il cane che si morde la coda

Alle 21:50, prima di quattro giorni senza nessuno alla tastiera, la coda era
vuota: 0 GPU in uso, 0 in attesa, e nessuna linea aveva il passo dopo in
coda.

Il piano scritto per quei giorni (sei corsie indipendenti) è stato rifiutato
a metà dal limite di `lrd_all_serial`: **10 lavori in coda per utente**,
quelli in attesa di una dipendenza compresi (`QOSMaxSubmitJobPerUserLimit`).
I limiti letti da Slurm la stessa sera (`sacctmgr show qos`): la QOS della
partizione, `lrd_all_serial`, ha `MaxSubmitPU=10`, `MaxJobsPU=2` e
`MaxTRESPU=cpu=8,mem=30800M,node=1` per tutti i lavori di un utente insieme,
4 ore al massimo. Un pacchetto chiede 30 GB, quindi ne gira uno alla volta,
non due. Esiste anche `qos_mserial` (20 core e 77 GB per utente, 4 ore,
nessun limite di invio indicato, con `OverPartQOS`, cioè sopra i limiti della
partizione), ma non è tra le QOS del nostro account: un invio di prova con
`--qos=qos_mserial` risponde `Invalid qos specification`.
Ogni round di training passa da lì una volta, per il pacchetto: unione
dell'adattatore, GGUF, lavoro solo CPU. Così ci passano anche le
ricostruzioni dei pesi uniti cancellati dalla pulizia dello scratch e le
scale degli adattatori. Sei corsie con due o tre round ciascuna ne chiedono
più di dieci già al momento dell'invio. Le corsie dopo le prime sono rimaste
fuori, alcune con le catene OPD già in coda e senza il pacchetto dietro.

È un circolo:
* i lavori su più nodi, o a nodo intero, aspettano ore prima di partire
  (9,5-10 ore la notte del 4 novembre; le prove di Mistral Large 4 su quattro
  nodi sono partite la mattina dopo l'invio);
* il lavoro si spezza quindi in tanti lavori piccoli, da 1-3 GPU e anelli
  di 2 ore, che partono subito;
* ma ogni lavoro piccolo produce un passo seriale, e oltre dieci in coda la
  partizione seriale rifiuta il resto: non si può mettere in coda abbastanza
  lavoro da coprire più giorni;
* e una coda che non copre più giorni si svuota quando nessuno guarda
  (26-28 e 29-30 novembre), e gli esperimenti aspettano chi li rimetta in
  coda.

Per uscirne abbiamo spostato il pacchetto, quando la coda seriale è piena,
su una GPU di `boost_usr_prod` (`submit_grpo_round.sh`, `lanes.sh`,
`cpu_part`). Costa circa un'ora GPU a round per un lavoro che non usa la GPU.
È poco rispetto a un piano fermo per giorni, ma non è il modo in cui il
sistema è pensato per essere usato. La domanda a CINECA è in
`fastlane-plan.md`, "Domande per CINECA", n. 8.

## 3-4 dicembre 2026: la coda vuota di nuovo, e la rete fra i nodi misurata

Il 4 dicembre la coda era di nuovo vuota: 0 GPU in uso, 0 in attesa. Le
cause sono due, ed entrambe sono nostre:
* **le catene sono finite prima della stima, e dietro non c'era niente.** Il
  30B a 3 epoche è finito in tempo, e così le corsie del piano del 2.
* **`k11-r2l` era stata dimensionata male:** 30 anelli per 5 epoche. Si è
  fermata al passo 48.287 su 53.915, senza adattatore, e la ricetta r2l-k1150
  dietro di lei è caduta tutta.

Le correzioni sono in `lanes.sh`: una catena di conoscenza ferma prima della
fine riprende con altri anelli, e un round il cui pacchetto è finito senza
GGUF viene rimesso in coda (`stale_round`).

**B0, l'all-reduce fra nodi interi** (job 65845716-19, `allreduce.jsonl`):
NCCL usa l'InfiniBand con GPUDirect RDMA (`NET/IB/0/GDRDMA`). Bus bandwidth
su messaggi da 1 GiB:

| nodi | GPU | busbw (GB/s) |
|---:|---:|---:|
| 1 | 4 | 200 |
| 2 | 8 | 84 |
| 4 | 16 | 49 |
| 8 | 32 | 49 |

Da 4 nodi in su la banda resta a ~48 GB/s, quella delle schede di rete di
un nodo: aggiungere nodi non la peggiora.

## 7-8 dicembre 2026: i nodi interi non partono

Per l'addestramento di tutti i pesi (la CPT, `cpt_full.py`) avevamo chiesto
nodi interi: uno per l'8B, due per il 14B. **Dopo 14 ore in coda nessuno dei
due aveva una partenza prevista** (`squeue --start`: N/A, motivo
`Priority`), mentre i lavori da 3 GPU partivano in pochi minuti e ne
avevamo 43 in esecuzione. È la stessa cosa vista il 4 novembre (regola 1 di
`forge/CLAUDE.md`), ma questa volta anche la notte non è bastata: la sera
del 4 novembre i nodi interi erano partiti dopo 9,5-10 ore, ora dopo 14 non
avevano nemmeno una data.

In pratica, su Leonardo il nodo intero è quasi mai utilizzabile per un
lavoro che deve partire in giornata. Quello che abbiamo fatto:
* **l'8B su 3 GPU di un nodo** (8-12-2026): lo stato dell'ottimizzatore
  diviso su tre schede invece di quattro, circa 42 GiB per scheda su 64. È
  partito subito: 7,7 secondi a passo, circa 6.400 token al secondo, un
  quarto più lento del nodo intero, ma in corsa invece che in coda;
* **il 14B su 3 GPU di due nodi**, circa 41 GiB per scheda. Lavori su più
  nodi da 3 GPU non li avevamo mai provati: dopo l'invio, partenza prevista
  N/A anche per loro. Se non partono, il 14B va su un solo nodo da 3 GPU
  con lo stato dell'ottimizzatore nella memoria del nodo, più lento ma
  nella forma che parte.

Il costo: le 14 ore di attesa, e una prova in più per lavoro (la forma da
3 GPU va verificata a parte). Il nodo intero resta in `sbatch_cpt_full.slurm`
come opzione sulla riga di comando, non più come forma predefinita.

## 9 dicembre 2026: partono 1 e 2 GPU, non 3

La mattina del 9 la partizione `boost_usr_prod` aveva **9.108 lavori in
attesa** (7.025 il 4 novembre) e 36 nodi liberi su 3.280. I nostri lavori da
1 GPU (gli SFT dell'8B) e da 2 GPU (lo SFT del 14B) sono **partiti entro
20-30 minuti** dall'invio; i 9 da 3 GPU pronti a partire (il prossimo anello
della CPT dell'8B, le domande nuove, i giudici degli esami) aspettavano su
`Priority` senza una partenza prevista, alcuni dal 4 dicembre. La lettura
più probabile: i nodi liberi sono tenuti per lavori grandi, e quello che
si libera sono pezzi di nodi già occupati, una o due GPU alla volta.

Quello che abbiamo fatto, senza cambiare la qualità di niente:
* **il giudice su 2 GPU** (`sbatch_judge.slurm`, da questo giorno): il
  modello da 61 GB in bf16 sta su due schede da 64 GB; stessi pesi, stessa
  decodifica, gli stessi voti;
* **le coppie di ragionamento su 2 GPU quando ne hanno 2**
  (`practical_sft.py`, `fit_gpus`): un maestro e il giudice, uno per scheda
  come prima; la metà delle coppie l'ora, le stesse coppie;
* **i lavori in coda spostati senza annullarli** (`reshape_pending.sh`,
  `scontrol update` di Gres, CPU per task e memoria, poi riletti): i giudici
  e le catene delle coppie.
Restano a 3 GPU la CPT (le serve la memoria di tre schede), le catene del
30B e le domande nuove (scritte da un lavoro solo, che su 2 GPU potrebbe
non finire nelle due ore).

## 16 dicembre 2026: l'accesso ai login sospeso

**Sera, i login chiusi.** Alle 20:21 l'avviso HPC-News di CINECA "Leonardo
& Pitagora: Temporary suspension of login nodes access due to security
vulnerability": per una nuova vulnerabilità di sicurezza critica l'accesso
ai nodi di login di Leonardo e di Pitagora è sospeso, con effetto
immediato, mentre si applicano le contromisure. Secondo l'avviso:
* i job in esecuzione continuano e sono sorvegliati, quelli in coda
  partono come al solito;
* i dati restano raggiungibili dai data mover del cluster;
* la riapertura sarà annunciata su HPC-News.

È il secondo fatto di sicurezza in pochi giorni: il 12/12 i due nodi della
partizione seriale (login08, login13) erano già giù dopo un incidente di
sicurezza (`forge/CLAUDE.md`, regola 4).

Per noi: finché i login restano chiusi non si dà nessun comando su
Leonardo, quindi niente `git pull` e nessun nuovo invio. Quello che era in
coda va avanti da sé, come vuole la regola 8 di `forge/CLAUDE.md`. Aspettano
la riapertura l'esame pratico controfattuale (`plans/2026-12-16-pcf.sh`,
scritto lo stesso pomeriggio) e, se non era già stato dato, il blocco degli
anelli in attesa dei due giri 14B del giro controfattuale, che senza il
blocco vanno avanti fino alla fine.

**23 dicembre, di nuovo dentro.** I login erano di nuovo aperti il 23/12
(l'ora dell'avviso di riapertura su HPC-News è da scrivere qui). Quello che
la settimana ha fatto da sola, da `sacct` dal 16/12 alle 20:00: tutti i job
partiti sono finiti COMPLETED, nessuno è morto per la chiusura. Il blocco dei
giri 14B non era stato dato, quindi i due giri controfattuali del 14B sono
arrivati in fondo (sei anelli ciascuno dopo le 20:00), con il loro
pacchetto, gli esami, l'esame controfattuale e la sonda della conoscenza. Lo
stesso giorno: il `git pull` della settimana prima e l'esame pratico
controfattuale. Alla riapertura 27 job aspettavano in coda e nessuno girava,
con zero ore GPU nelle 24 ore prima (`status.sh`), e l'allocazione era al 21%
al giorno 52 di 93.

## Cosa ci è costato

Da tenere aggiornato con `sacct` e con le serie sopra:
* ore GPU perse per job morti a causa dell'infrastruttura: (al 4/11: nessuna
  misurata; i job morti quel giorno avevano errori nostri, cioè le catene
  A1 e il file sbagliato dell'esame di Flash-Next);
* ore di lavoro ferme per il fermo del 4/11: dal pomeriggio alle 18 circa;
* login chiusi per la vulnerabilità del 16/12: dalle 20:21 a non oltre il
  23/12 (l'ora della riapertura su HPC-News è da scrivere); i job hanno
  continuato a girare e nessuno è morto per la chiusura;
* attese in coda per forma di job: dai rapporti delle prove e da
  `queue-stats`;
* dal 1/12, i pacchetti finiti su una GPU perché la coda seriale era piena
  (`sacct` sui lavori `eullm-package-*` in `boost_usr_prod`), circa un'ora GPU
  l'uno.
* dal 7/12, le attese dei nodi interi: 14 ore senza partenza prevista per la
  CPT dell'8B e del 14B, poi spostate su 3 GPU per nodo.
