import json
import os
import hashlib

# Synthetic data to balance the dataset
synthetic_data = [
    # Science (aiming for ~30)
    "Quantum physics explores the behavior of matter and energy at the molecular, atomic, nuclear, and even smaller microscopic levels.",
    "Biology is the natural science that studies life and living organisms, including their physical structure, chemical processes, molecular interactions, physiological mechanisms, development and evolution.",
    "Chemistry is the scientific discipline involved with elements and compounds composed of atoms, molecules and ions.",
    "Astronomy is a natural science that studies celestial objects and phenomena.",
    "Earth science or geoscience includes all fields of natural science related to the planet Earth.",
    "Physics is the natural science that studies matter, its motion and behavior through space and time, and the related entities of energy and force.",
    "The scientific method is an empirical method of acquiring knowledge.",
    "Genetics is a branch of biology concerned with the study of genes, genetic variation, and heredity in organisms.",
    "Ecology is the study of the relationships between living organisms, including humans, and their physical environment.",
    "Zoology is the branch of biology that studies the animal kingdom.",
    "Botany is the branch of biology that deals with the study of plants.",
    "Microbiology is the study of microscopic organisms, such as bacteria, viruses, archaea, fungi and protozoa.",
    "Neuroscience is the scientific study of the nervous system.",
    "Psychology is the science of mind and behavior.",
    "Computer science is the study of computation, automation, and information.",
    "Mathematics is an area of knowledge that includes the topics of numbers, formulas and related structures, shapes and the spaces in which they are contained, and quantities and their changes.",
    "Logic is the study of correct reasoning.",
    "Statistics is the discipline that concerns the collection, organization, analysis, interpretation, and presentation of data.",
    "Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans.",
    "Robotics is an interdisciplinary branch of computer science and engineering.",

    # Love (aiming for ~30)
    "Love is a variety of different feelings, states, and attitudes that ranges from interpersonal affection to pleasure.",
    "Romance is the expressive and pleasurable feeling from an emotional attraction towards another person.",
    "Affection is a feeling of liking and caring for someone or something.",
    "Deep affection and emotional attachment are central to the concept of love.",
    "She felt a strong sense of love and devotion towards her family.",
    "Their relationship was built on mutual trust, respect, and enduring love.",
    "He fell in love with her kindness and intelligence.",
    "Unconditional love is known as affection without any limitations, or love without conditions.",
    "Love can refers to an emotion of a strong attraction and personal attachment.",
    "Compassion and love are virtues in many religious traditions.",
    "The couple celebrated their love with a grand wedding.",
    "Love involves strong feelings of intimacy, passion, and commitment.",
    "Maternal love is the affection a mother feels for her child.",
    "Platonic love is a type of love that is not romantic.",
    "Self-love is regard for one's own well-being and happiness.",
    "Love is patient, love is kind.",
    "They shared a passionate love that lasted a lifetime.",
    "Friendship is a relationship of mutual affection between people.",
    "To love and be loved is the greatest happiness.",
    "Heartbreak is the intense pain associated with the loss of a loved one.",

    # Fiction (aiming for ~30)
    "Fiction is the classification for any story or setting that is derived from imagination rather than from history or fact.",
    "Science fiction is a genre of speculative fiction that typically deals with imaginative and futuristic concepts.",
    "Fantasy is a genre of speculative fiction set in a fictional universe, often inspired by real world myth and folklore.",
    "The novel is a long work of narrative fiction, typically written in prose and published as a book.",
    "A short story is a piece of prose fiction that can typically be read in one sitting.",
    "Mystery fiction is a genre of fiction that usually involves a mysterious death or a crime to be solved.",
    "Horror fiction is a genre of fiction which is intended to, or has the capacity to frighten, scare, disgust, or startle its readers.",
    "Historical fiction is a literary genre in which the plot takes place in a setting located in the past.",
    "Literary fiction is a term used to distinguish certain fictional works that possess specific artistic qualities.",
    "Fan fiction is fiction about characters or settings from an original work of fiction, created by fans of that work.",
    "The plot of the story revolves around a fictional war.",
    "Characters in fiction are often based on real people.",
    "The setting of the fictional world was detailed and immersive.",
    "Narrative fiction tells a story.",
    "Flash fiction is a style of fictional literature or fiction of extreme brevity.",
    "Young adult fiction is a category of fiction written for readers from 12 to 18 years of age.",
    "Crime fiction is the literary genre that fictionalises crimes, their detection, criminals, and their motives.",
    "Adventure fiction is a genre of fiction that usually presents danger, or gives the reader a sense of excitement.",
    "Realistic fiction is a genre consisting of stories that could have actually occurred to people or animals in a believable setting.",
    "Fictional characters often face conflicts that drive the narrative."
]

output_path = "c:/Code/Py/AutoTorchLab/data/processed/corpus.jsonl"

with open(output_path, 'a', encoding='utf-8') as f:
    for text in synthetic_data:
        # Create a dummy doc entry
        doc_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        entry = {
            "id": doc_hash,
            "url": "synthetic://augment",
            "text": text
        }
        f.write(json.dumps(entry) + '\n')

print(f"Appended {len(synthetic_data)} synthetic samples to {output_path}")
