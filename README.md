# Full-Text Search Engine
A search engine that finds words in documents.

**HOSTED LIVE: https://adarshjayaram.pythonanywhere.com/**

## How to run this program locally

Requires Python 3.10+.

1. `git clone https://github.com/5jayarama/SearchEngine.git`
2. `cd SearchEngine`
3. `pip install -r requirements.txt` (use `pip3` if `pip` isn't found)
4. `python app.py` (use `python3` if `python` isn't found)
5. Open http://localhost:5000/ in any browser. It will load with 10 sample documents already indexed.

## How the results ranking works

The program ranks by number of matches, then by distance after all documents with matched terms are exhausted. Score is the tiebreaker if the number of matched terms or the distance is equal between documents.

**How score works:** This program uses a BM25 relevance score. In short, it first checks how often the search terms appear, and then divides it by the length of the document. It's a simple search algorithm to prioritize documents that center around the searched term, or in other words to search for the most *relevant* document. When nothing matches exactly, score instead comes from the nearest similar word found in that document.

**How distance works:** Distance, again, is very simple: it is the number of characters differing from the searched term. For instance, catz has a distance of 1, because one character is different. But so does rats, which is much less likely to be a typo. Anything with a distance above 1 usually means the words aren't really alike, it's just the closest term available.

**How autocorrect works:** If there are no exact matches in the documents, the system will autocorrect by up to one distance to the closest matching term.

## How the program works

## How the program works

### How the files are read
extract_text(): Basically, this function will turn each doc or pdf into a string. One long string.

### Tokenizer
```
"The state of the art: cats chase mice, 3 times a day!"
-> {state:1, art:1, cats:1, chase:1, mice:1, 3:1, times:1, day:1}
```
The program lowercases the string, and then uses the regex `[a-z0-9]+` to pull out each word, which drops punctuation and spaces, then removes filler words like "a", "the", etc.

### Indexing
```
index["cats"].add("upload-123")
index["mice"].add("upload-123")
```
The program maps each real word to each document. Now the search will be super efficient.

### Scoring
The score is calculated with BM25 scoring. An algorithm I found online. Long documents shouldn't be put forth just because they have more words.

Why tokenizing matters: "Cats", "cats," and "CATS!" all become cats. So the score is more accurate.

## Limitations (known, not accidental)

- **No operator precedence.** `cats AND dogs OR birds` evaluates strictly
  left to right (`(cats AND dogs) OR birds`), not with OR/AND precedence
  like a programming language. A real query planner would build an
  actual expression tree; this doesn't, to keep the parser simple.
- **No Miscellaneous Words** words like "and", "a", "the", "that" are
  not searchable. They were removed on tokenize to make the program
  more efficient at searching.
- **No persistence.** Everything lives in memory and resets on restart
- **`/api/browse` returning every document doesn't scale to a real
  corpus.** It's fine for tens or hundreds of documents (the UI use
  case here); at web scale you'd never return the full corpus for every
  query. This is a demo/browsing convenience, not how production search
  results pages work.
- **Scanned PDFs are not supported** A scanned PDF is just an image of
  a page. This program only supports text pdfs and docs

