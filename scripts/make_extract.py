import pymupdf

OFFSET = 0
START, END = 15, 110   # pages imprimées = pages du PDF

src = pymupdf.open("data/manuel_complet.pdf")   # ton vrai nom de fichier
out = pymupdf.open()
out.insert_pdf(src, from_page=START + OFFSET - 1, to_page=END + OFFSET - 1)
out.save("data/manuel_extrait.pdf")
print("Pages dans l'extrait :", len(out))