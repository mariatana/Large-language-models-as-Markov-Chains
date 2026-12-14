
import numpy as np
import torch
import torch.nn as nn

np.random.seed(42)
torch.manual_seed(42)

K = 3  # Anca: fereastra de context (câți biți ține minte modelul)
lungime_sir = 40
sir_biti = [0, 0, 0]  #Anca: pornim cu [0, 0, 0]

for i in range(lungime_sir - 3):
    bit_1, bit_2, bit_3 = sir_biti[-3], sir_biti[-2], sir_biti[-1]
    urmatorul_bit = (bit_1 + bit_2 + bit_3) % 2

    # Anca: adaugam 15% zgomot ca sa greseasca in anumite cazuri si sa vedem diferenta de erori
    if np.random.rand() < 0.15:
        urmatorul_bit = 1 - urmatorul_bit

    sir_biti.append(urmatorul_bit)

date_intrare = []
raspunsuri_corecte = []

# Maria: pentru secvențele mai scurte de 3 biți de la început, completăm în stânga cu 2 (spațiu gol )
for i in range(1, len(sir_biti)):
    if i == 1:
        fereastra = [2, 2, sir_biti[0]]
    elif i == 2:
        fereastra = [2, sir_biti[0], sir_biti[1]]
    else:
        fereastra = [sir_biti[i-3], sir_biti[i-2], sir_biti[i-1]]

    date_intrare.append(fereastra)
    raspunsuri_corecte.append(sir_biti[i])

#Anca: Transformăm listele în formatul pe care îl înțelege PyTorch (tensori)
X = torch.tensor(date_intrare, dtype=torch.long)
Y = torch.tensor(raspunsuri_corecte, dtype=torch.long)

# model1: couting (Doar numără de câte ori apare 0 și 1) 
numaratoare = {}

for i in range(len(date_intrare)):
    cheie = tuple(date_intrare[i])  # Anca :transformăm lista [0, 1, 1] în tuplu (0, 1, 1)
    raspuns = raspunsuri_corecte[i]

    if cheie not in numaratoare:
        numaratoare[cheie] = [0.001, 0.001]  # Anca: punem un număr mic ca să evităm împărțirea la 0

    numaratoare[cheie][raspuns] = numaratoare[cheie][raspuns] + 1


# model 2: simpleMLP (O rețea neurală simplă) 
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=3, embedding_dim=8) #Anca: transforma fiecare numar in vector de cate 8, la inceput aleator
        self.strat1 = nn.Linear(24, 16) #Anca:din cele 24 de casute, se comprima la 16
        self.activare = nn.ReLU() #Anca:numerele negative se transforma in 0, iar cele pozitive ramana la fel, pentru a se respecta regula de paritate
        self.strat2 = nn.Linear(16, 2) #Anca:se formeaza 2 iesiri, una pentru 0, iar cealalta pentru 1

    def forward(self, x):
        x = self.embedding(x)
        x = x.reshape(x.shape[0], 24)
        x = self.strat1(x)
        x = self.activare(x)
        scoruri = self.strat2(x) #AncaL:aici se salveaza rezultatele pentru 0 si 1
        return scoruri


# mdoel 3: Attention-Only GPT (Doar mecanismul de Attention, fără MLP) 
class AttentionOnlyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 8) # Maria: pentru fiecare bit se face vectorul de embedding
        self.pozitie = nn.Embedding(3, 8)  #Anca: ca să știe cine e pe locul 1, 2 și 3
        self.attention = nn.MultiheadAttention(embed_dim=8, num_heads=1, batch_first=True)
        # Maria: un singur capat de atentie
        # Maria: batch_first spune: mai intai batch-ul, adica 199 in cazul nostru ( apoi lungimea (3) si nr de trasaturi pt fiecare bit (8))
        self.iesire = nn.Linear(8, 2)

    def forward(self, x):
        pozitii = torch.tensor([[0, 1, 2]])
        h = self.embedding(x) + self.pozitie(pozitii) #Anca: fiecare numar primeste o pozitie pentru a fi pastrata logica propozitiei
        # Maria: Mască ca fiecare token să nu trișeze uitându-se la tokenii din viitor
        masca = torch.triu(torch.ones(3, 3) * float('-inf'), diagonal=1) #Anca: aici se formeaza masca pentru ca cifrele sa nu se uite in viitor, au voie sa se uite doar in spate si la ele insasi
        rezultat_attn, _ = self.attention(h, h, h, attn_mask=masca) # Anca:cifrele se uita la cele de dinainte, formeaza o "sedinte" ca sa calculeze probabilitatile

        h = h + rezultat_attn # Anca: pe langa rezultatele pe care deja le avea, il adauga si pe cel nou
        ultimul_token = h[:, 2, :] # Anca: se uita doar la ultima cifra, deoarece ea le a vazut pe ambele de dinainte si are cel mai bun calcul
        return self.iesire(ultimul_token)


# model 4: (Transformer complet: Attention + MLP) 
class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 8)
        self.pozitie = nn.Embedding(3, 8)
        self.attention = nn.MultiheadAttention(embed_dim=8, num_heads=1, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(8, 16), # Maria: extinde rezultatul de la Attention intr-o lista de 16 neuroni
            nn.ReLU(),
            nn.Linear(16, 8) # Maria: inapoi la 8 numere ca sa aiba aceeasi lungime cu vectorul initial h
        )
        self.iesire = nn.Linear(8, 2)

    def forward(self, x):
        pozitii = torch.tensor([[0, 1, 2]])
        h = self.embedding(x) + self.pozitie(pozitii)

        masca = torch.triu(torch.ones(3, 3) * float('-inf'), diagonal=1)
        rezultat_attn, _ = self.attention(h, h, h, attn_mask=masca)
        h = h + rezultat_attn
        #Anca: dupa ce tokenii vorbesc intre ei, trec prin "calculatorul" logic pentru a vedea regula
        h = h + self.mlp(h) #Anca: aici isi da seama de regula de paritate, dupa antrenare
        ultimul_token = h[:, 2, :]
        return self.iesire(ultimul_token)


def antreneaza_model(model, nume_model):
    optimizator = torch.optim.Adam(model.parameters(), lr=0.01)
    functie_eroare = nn.CrossEntropyLoss() # Anca:compara ce a prezis modelul cu raspunsul real si calculeaza eroarea

    for epoca in range(300):
        optimizator.zero_grad()          # Anca:reseteaza calculele de la pasul anterior
        predictii = model(X)
        eroare = functie_eroare(predictii, Y)  # Anca:se calculeaza cat de mult a gresit
        eroare.backward()                # Anca:se duce inapoi si cauta unse s a produs greseala
        optimizator.step()               #Anca:corecteaza greseala

    print(f"{nume_model} eroare model: {eroare.item():.4f}")

model_mlp = SimpleMLP()
model_attn = AttentionOnlyGPT()
model_gpt = MiniGPT()

antreneaza_model(model_mlp, "SimpleMLP")
antreneaza_model(model_attn, "Attention-Only GPT")
antreneaza_model(model_gpt, "Mini-GPT")


toate_starile = [
    [0], [1],                                                           
    [0, 0], [0, 1], [1, 0], [1, 1],                                    
    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],                         
    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
]

def obtine_probabilitati(model, stare, temperatura=1.0):
    if len(stare) == 1:
        fereastra = [2, 2, stare[0]]
    elif len(stare) == 2:
        fereastra = [2, stare[0], stare[1]]
    else:
        fereastra = stare

    # Cazul 1: Modelul Counting
    if model == "Counting":
        cheie = tuple(fereastra)
        if cheie in numaratoare:
            c0, c1 = numaratoare[cheie]
            total = c0 + c1
            return [c0 / total, c1 / total]
        else:
            return [0.5, 0.5]  #Anca: daca nu a vazut starea pana acum, returneaza 50%/50%

    # Cazul 2: Rețelele neurale (MLP, AttentionOnly, MiniGPT)
    with torch.no_grad():
        intrare = torch.tensor([fereastra], dtype=torch.long) #Anca:aici scoate scorurile brute, care pot fi negativa sau pozitive, dar nu pot fi luate ca procente*
        scoruri = model(intrare) / temperatura #Anca si Maria: cu cat temperatura e mai mica, cu atat diferenta dintre scoruri creste(100% vs. 0%), cu cat e mai mare, cu atat se apropie mai mult de exhilibru(50% vs. 50%)
        probabilitati = torch.softmax(scoruri, dim=1) #Anca: de aceea aici trece prin softmax ca sa le transforme in procente
        return probabilitati[0].tolist()

def construieste_matricea_Q(model, temperatura=1.0):
    Q = np.zeros((14, 14))
    for rand in range(14):
        stare_curenta = toate_starile[rand]
        prob_0, prob_1 = obtine_probabilitati(model, stare_curenta, temperatura)

        for bit_nou in [0, 1]:
            if len(stare_curenta) < 3:
                stare_urmatoare = stare_curenta + [bit_nou] # daca sunt mai putin de 3 biti, doar se adaduga unul la final
            else:
                stare_urmatoare = [stare_curenta[1], stare_curenta[2], bit_nou]# daca are deja 3 biti, il stergem pe cel din stanga si adaugam altul in dreapta

            coloana = toate_starile.index(stare_urmatoare)
            if bit_nou == 0:
                Q[rand, coloana] = prob_0
            else:
                Q[rand, coloana] = prob_1
    return Q


# Pasul asta e putin redundant, dar il lasam aici : )
print("\nTestăm ce prezic modelele pentru următorul bit = 1 ")
modele_de_testat = [
    ("Counting", "Counting"),
    ("SimpleMLP", model_mlp),
    ("Attention-Only GPT", model_attn),
    ("Mini-GPT", model_gpt)
]

stari_test = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]]

for nume, mod in modele_de_testat:
    rezultate = []
    for s in stari_test:
        p0, p1 = obtine_probabilitati(mod, s)
        rezultate.append(f"{s}: {round(p1, 2)}")
    print(f"{nume:20s} -> " + " | ".join(rezultate))

# Anca: Exemplu cum obtii matricea Q_f si distributia stationară (Q la puterea 100.000) pentru Mini-GPT:
# afisarea completa a matricei Q_f (14 x 14) ai a matricei stationare
etichete_stari = ["".join(str(b) for b in s) for s in toate_starile]
np.set_printoptions(linewidth=200, suppress=True)
print("Starile:", etichete_stari)
print(np.round(Q_gpt, 2))

print("\n Distrib. stationara:")
print(np.round(Q_stationar, 2))

# Anca: 2. Afisare vizuala (Heatmap exact ca in Figura 4a si 4b din articol)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
im1 = axes[0].imshow(Q_gpt, vmin=0, vmax=1, cmap="magma_r")
axes[0].set_xticks(range(14))
axes[0].set_yticks(range(14))
axes[0].set_xticklabels(etichete_stari, rotation=90, fontsize=9)
axes[0].set_yticklabels(etichete_stari, fontsize=9)
axes[0].set_title("Matricea de tranzitie $Q_f$ (Mini-GPT)")
axes[0].set_xlabel("Starea urmatoare")
axes[0].set_ylabel("Starea curenta")

im2 = axes[1].imshow(Q_stationar, vmin=0, vmax=1, cmap="magma_r")
axes[1].set_xticks(range(14))
axes[1].set_yticks(range(14))
axes[1].set_xticklabels(etichete_stari, rotation=90, fontsize=9)
axes[1].set_yticklabels(etichete_stari, fontsize=9)
axes[1].set_title("Distributia stationaa $Q_f^{100000}$ (după $10^5$ pași)")
axes[1].set_xlabel("Starea urmatoare")
axes[1].set_ylabel("Starea curenta")

fig.colorbar(im2, ax=axes.ravel().tolist(), shrink=0.8, label="Probabilitatea de tranziție")
plt.savefig("grafic_matrice_Q_completa.png", dpi=300, bbox_inches="tight")
plt.show()

def calculeaza_eroarea_medie(model):
    stari_3 = [
        [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
        [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
    ]
    eroare_totala = 0.0
    for s in stari_3:
        prob_reala_1 = float(sum(s) % 2)  #Anca si Maria: se calculeaza probabilitatea reala
        _, prob_model_1 = obtine_probabilitati(model, s) #vedem catat probabilitate a acordat bitului 1
        eroare_totala += abs(prob_model_1 - prob_reala_1) #calculam eroarea medie (dTV)
    return eroare_totala / 8.0

lungimi_test = [15, 30, 60, 120, 200]
erori_counting, erori_mlp, erori_attn, erori_gpt = [], [], [], []

for L in lungimi_test:
    sir_nou = [0, 1, 1] #Anca: se genereaza un nou sir cu zgomot, ca sa nu ramana blocat intr un ciclu repetitiv
    for _ in range(L - 3):
        bit = (sir_nou[-3] + sir_nou[-2] + sir_nou[-1]) % 2
        if np.random.rand() < 0.10:
            bit = 1 - bit
        sir_nou.append(bit)

    X_nou, Y_nou = [], []
    for i in range(1, len(sir_nou)):
        if i == 1:
            f = [2, 2, sir_nou[0]]
        elif i == 2:
            f = [2, sir_nou[0], sir_nou[1]]
        else:
            f = [sir_nou[i-3], sir_nou[i-2], sir_nou[i-1]]
        X_nou.append(f)
        Y_nou.append(sir_nou[i])

    numaratoare.clear()
    for i in range(len(X_nou)):  #Anca: antrenam modelul counting pe sirul nou si salvam eroarea medie
        cheie = tuple(X_nou[i])
        if cheie not in numaratoare:
            numaratoare[cheie] = [0.001, 0.001]
        numaratoare[cheie][Y_nou[i]] += 1
    erori_counting.append(calculeaza_eroarea_medie("Counting"))

    X = torch.tensor(X_nou, dtype=torch.long)
    Y = torch.tensor(Y_nou, dtype=torch.long)

    m_mlp, m_attn, m_gpt = SimpleMLP(), AttentionOnlyGPT(), MiniGPT() #Anca: antrenam modelele pe sirul nou si salvam erorile medii
    antreneaza_model(m_mlp, "SimpleMLP")
    antreneaza_model(m_attn, "AttentionOnly")
    antreneaza_model(m_gpt, "MiniGPT")

    erori_mlp.append(calculeaza_eroarea_medie(m_mlp))
    erori_attn.append(calculeaza_eroarea_medie(m_attn))
    erori_gpt.append(calculeaza_eroarea_medie(m_gpt))

# Anca:facem graficul corespunzator erorilor
plt.figure(figsize=(8, 5))
plt.plot(lungimi_test, erori_counting, marker='o', label='Counting')
plt.plot(lungimi_test, erori_mlp, marker='s', label='SimpleMLP')
plt.plot(lungimi_test, erori_attn, marker='^', label='Attention-Only GPT')
plt.plot(lungimi_test, erori_gpt, marker='D', label='Mini-GPT')

plt.title("Comparația celor 4 modele (Eroarea d_TV vs. Lungimea șirului)")
plt.xlabel("Lungimea șirului de antrenare (biți)")
plt.ylabel("Eroarea medie d_TV")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.savefig("grafic_A_comparatie.png", dpi=300)
plt.show()

stari_3 = [
    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]
]
etichete_x = ["000", "001", "010", "011", "100", "101", "110", "111"]

#Anca si MAria: calculam probabilitatea la toate modelele, dar si cea reala pentru bitul 1
prob_reale = [float(sum(s) % 2) for s in stari_3]
prob_counting = [obtine_probabilitati("Counting", s)[1] for s in stari_3]
prob_mlp = [obtine_probabilitati(model_mlp, s)[1] for s in stari_3]
prob_attn = [obtine_probabilitati(model_attn, s)[1] for s in stari_3]
prob_gpt = [obtine_probabilitati(model_gpt, s)[1] for s in stari_3]

#desenam graficul
x = np.arange(len(stari_3))
latime = 0.16

plt.figure(figsize=(11, 5))

plt.bar(x - 2 * latime, prob_reale, width=latime, color='black', alpha=0.75, label='Adevărul real')
plt.bar(x - 1 * latime, prob_counting, width=latime, label='1.Counting')
plt.bar(x + 0 * latime, prob_mlp, width=latime, label='2. SimpleMLP')
plt.bar(x + 1 * latime, prob_attn, width=latime, label='3.Attention-Only GPT')
plt.bar(x + 2 * latime, prob_gpt, width=latime, label='4. Mini-GPT')

plt.xticks(x, etichete_x, fontsize=11)
plt.ylim(0, 1.12)
plt.axhline(0.5, color='gray', linestyle=':', linewidth=1, label='Prag decizie-50%')

plt.title("Predictiile modelelor pe cele 8 stari (Probabilitatea ca urmatorul bit sa fie 1)")
plt.xlabel("Fereastra de 3 biti (Starea curentă)")
plt.ylabel("Probabilitatea prezisa pentru bitul 1")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(ncol=3, loc='upper center')
plt.tight_layout()
plt.savefig("grafic_D_stari.png", dpi=300)
plt.show()