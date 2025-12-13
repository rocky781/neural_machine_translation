import os
import random
import urllib.request

from config import DATA_DIR


SAMPLE_PAIRS = [
    ("Hello, how are you?", "Bonjour, comment allez-vous?"),
    ("I am a student.", "Je suis un étudiant."),
    ("The weather is nice today.", "Le temps est beau aujourd'hui."),
    ("Where is the library?", "Où est la bibliothèque?"),
    ("I love programming.", "J'aime la programmation."),
    ("Good morning!", "Bonjour!"),
    ("Thank you very much.", "Merci beaucoup."),
    ("What time is it?", "Quelle heure est-il?"),
    ("I am learning French.", "J'apprends le français."),
    ("The book is on the table.", "Le livre est sur la table."),
    ("She is my friend.", "Elle est mon amie."),
    ("We are going to the park.", "Nous allons au parc."),
    ("He likes to read books.", "Il aime lire des livres."),
    ("Can you help me?", "Pouvez-vous m'aider?"),
    ("I need water please.", "J'ai besoin d'eau s'il vous plaît."),
    ("The cat is sleeping.", "Le chat dort."),
    ("It is very cold outside.", "Il fait très froid dehors."),
    ("I have two brothers.", "J'ai deux frères."),
    ("She plays the piano.", "Elle joue du piano."),
    ("We eat dinner at seven.", "Nous dînons à sept heures."),
    ("The movie was great.", "Le film était super."),
    ("I work in an office.", "Je travaille dans un bureau."),
    ("Do you speak English?", "Parlez-vous anglais?"),
    ("The sun is shining.", "Le soleil brille."),
    ("I like coffee in the morning.", "J'aime le café le matin."),
    ("They are playing football.", "Ils jouent au football."),
    ("My name is Rakesh.", "Mon nom est Rakesh."),
    ("The train arrives at noon.", "Le train arrive à midi."),
    ("I want to travel the world.", "Je veux voyager dans le monde."),
    ("She studies mathematics.", "Elle étudie les mathématiques."),
    ("The flowers are beautiful.", "Les fleurs sont belles."),
    ("He drives a red car.", "Il conduit une voiture rouge."),
    ("We live in a big city.", "Nous vivons dans une grande ville."),
    ("I enjoy listening to music.", "J'aime écouter de la musique."),
    ("The dog is running fast.", "Le chien court vite."),
    ("Please open the door.", "Veuillez ouvrir la porte."),
    ("I am tired today.", "Je suis fatigué aujourd'hui."),
    ("She cooks delicious food.", "Elle cuisine de la nourriture délicieuse."),
    ("The children are laughing.", "Les enfants rient."),
    ("I will call you tomorrow.", "Je vous appellerai demain."),
    ("He is a good teacher.", "C'est un bon professeur."),
    ("We need more time.", "Nous avons besoin de plus de temps."),
    ("The store is closed.", "Le magasin est fermé."),
    ("I bought a new phone.", "J'ai acheté un nouveau téléphone."),
    ("She sings very well.", "Elle chante très bien."),
    ("The sky is blue.", "Le ciel est bleu."),
    ("I am reading a novel.", "Je lis un roman."),
    ("He went to the hospital.", "Il est allé à l'hôpital."),
    ("We should leave now.", "Nous devrions partir maintenant."),
    ("The exam is tomorrow.", "L'examen est demain."),
    ("I like to swim in summer.", "J'aime nager en été."),
    ("She writes poems.", "Elle écrit des poèmes."),
    ("The baby is crying.", "Le bébé pleure."),
    ("I forgot my keys.", "J'ai oublié mes clés."),
    ("He speaks three languages.", "Il parle trois langues."),
    ("We watched a documentary.", "Nous avons regardé un documentaire."),
    ("The garden is very green.", "Le jardin est très vert."),
    ("I am going to school.", "Je vais à l'école."),
    ("She dances gracefully.", "Elle danse gracieusement."),
    ("The meeting starts at two.", "La réunion commence à deux heures."),
    ("I love my family.", "J'aime ma famille."),
    ("He fixed the computer.", "Il a réparé l'ordinateur."),
    ("We celebrated her birthday.", "Nous avons fêté son anniversaire."),
    ("The river flows slowly.", "La rivière coule lentement."),
    ("I passed the test.", "J'ai réussi le test."),
    ("She is wearing a dress.", "Elle porte une robe."),
    ("The museum opens at nine.", "Le musée ouvre à neuf heures."),
    ("I prefer tea over coffee.", "Je préfère le thé au café."),
    ("He painted the wall white.", "Il a peint le mur en blanc."),
    ("We played chess yesterday.", "Nous avons joué aux échecs hier."),
    ("The airplane landed safely.", "L'avion a atterri en toute sécurité."),
    ("I am writing a letter.", "J'écris une lettre."),
    ("She finished her homework.", "Elle a terminé ses devoirs."),
    ("The restaurant serves pasta.", "Le restaurant sert des pâtes."),
    ("I clean my room every week.", "Je nettoie ma chambre chaque semaine."),
    ("He planted a tree.", "Il a planté un arbre."),
    ("We saw a rainbow.", "Nous avons vu un arc-en-ciel."),
    ("The clock is broken.", "L'horloge est cassée."),
    ("I always wake up early.", "Je me réveille toujours tôt."),
    ("She takes the bus to work.", "Elle prend le bus pour aller au travail."),
    ("The winter is very long.", "L'hiver est très long."),
    ("I enjoy cooking at home.", "J'aime cuisiner à la maison."),
    ("He repaired his bicycle.", "Il a réparé son vélo."),
    ("We adopted a puppy.", "Nous avons adopté un chiot."),
    ("The road is slippery.", "La route est glissante."),
    ("I believe in hard work.", "Je crois au travail acharné."),
    ("She lost her wallet.", "Elle a perdu son portefeuille."),
    ("The lecture was boring.", "Le cours était ennuyeux."),
    ("I drink milk every day.", "Je bois du lait tous les jours."),
    ("He climbed the mountain.", "Il a grimpé la montagne."),
    ("We learned something new.", "Nous avons appris quelque chose de nouveau."),
    ("The bridge is very old.", "Le pont est très vieux."),
    ("I sent an email.", "J'ai envoyé un email."),
    ("She organized the files.", "Elle a organisé les dossiers."),
    ("The concert was amazing.", "Le concert était incroyable."),
    ("I must study harder.", "Je dois étudier plus dur."),
    ("He arrived late.", "Il est arrivé en retard."),
    ("We donated to charity.", "Nous avons fait un don à la charité."),
    ("The phone is ringing.", "Le téléphone sonne."),
    ("I graduated last year.", "J'ai obtenu mon diplôme l'année dernière."),
]


def generate_augmented_pairs(base_pairs, target_count=2000):
    augmented = list(base_pairs)
    templates_en = [
        "I think that {}",
        "Do you know that {}",
        "It is true that {}",
        "Everyone says that {}",
    ]
    templates_fr = [
        "Je pense que {}",
        "Savez-vous que {}",
        "Il est vrai que {}",
        "Tout le monde dit que {}",
    ]

    while len(augmented) < target_count:
        src, tgt = random.choice(base_pairs)
        src_lower = src[0].lower() + src[1:]
        tgt_lower = tgt[0].lower() + tgt[1:]
        idx = random.randint(0, len(templates_en) - 1)
        new_src = templates_en[idx].format(src_lower)
        new_tgt = templates_fr[idx].format(tgt_lower)
        augmented.append((new_src, new_tgt))

    return augmented


def prepare_dataset(output_dir=None):
    if output_dir is None:
        output_dir = DATA_DIR

    os.makedirs(output_dir, exist_ok=True)

    random.seed(42)
    all_pairs = generate_augmented_pairs(SAMPLE_PAIRS, target_count=2000)
    random.shuffle(all_pairs)

    split_idx = int(0.9 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    train_path = os.path.join(output_dir, "train.tsv")
    with open(train_path, "w", encoding="utf-8") as f:
        for src, tgt in train_pairs:
            f.write(f"{src}\t{tgt}\n")

    val_path = os.path.join(output_dir, "val.tsv")
    with open(val_path, "w", encoding="utf-8") as f:
        for src, tgt in val_pairs:
            f.write(f"{src}\t{tgt}\n")

    print(f"Created {len(train_pairs)} training pairs -> {train_path}")
    print(f"Created {len(val_pairs)} validation pairs -> {val_path}")

    return train_path, val_path


if __name__ == "__main__":
    prepare_dataset()
