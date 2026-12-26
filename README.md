# Seokhun Park — personal homepage

Static site (plain HTML, CSS and a little JavaScript) served by GitHub Pages.

| page | file |
|---|---|
| Home | `index.html` |
| News | `news.html` |
| Publications | `publications.html` |
| Experience | `experience.html` |
| Awards | `awards.html` |
| Notes | `notes.html` (list), `note.html` (one note) |

The menu is repeated at the top of every page, so a change to it has to be made in each file.

## Adding a note

1. Copy `notes/_template.md` to a new file in `notes/`, for example `notes/variational-inference.md`, and write in Markdown.
   Formulas go between `$...$` or `$$...$$`.
2. Add the file name without `.md` to `notes/list.json`: `["variational-inference"]`.

The list sorts notes by date and groups them by category. Figures go in `images/notes/`.

## Preview

```
python -m http.server 8765
```

Links marked `class="todo"` are hidden until their URL is filled in.
