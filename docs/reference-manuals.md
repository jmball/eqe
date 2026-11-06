# Local instrument manuals

The manuals used for lock-in design are cached under ref/ at the repository root.
That directory is ignored by Git, including extracted text used for local searches.
Read the cached files before downloading another copy. Refresh explicitly when a
new revision is needed; these filenames identify the cached copies, not a promise
that the publisher's current URL will always contain the same revision.

Downloaded on 2026-11-06:

| Instrument | Local PDF | Revision | Publisher source |
| --- | --- | --- | --- |
| SRS SR830 | ref/SR830m.pdf | 2.5, October 2011 | [SR830 manual](https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf) |
| SRS SR860 | ref/SR860m.pdf | 2.11 | [SR860 manual](https://www.thinksrs.com/downloads/pdfs/manuals/SR860m.pdf) |
| Zurich Instruments MFLI | ref/ziMFLI_UserManual.pdf | 26.10 | [MFLI manual](https://docs.zhinst.com/pdf/ziMFLI_UserManual.pdf) |

The corresponding .txt files were produced with pdftotext -layout and are also
cached locally. Search those with rg; check the PDF when diagrams or table layout
matter. No live instruments were accessed to obtain these references.

SHA-256 checksums of the PDFs:

```text
b5e7b3ef1e0ef576a2c8b52078dbc1a94752402652a23d0f48f05666da7d0050  SR830m.pdf
864fbe73ca5d53f1e643b5c2180e5d47092114783f39f537ddf0a0cfd4ba1262  SR860m.pdf
4827b5d4c8c2286fc4fb5adfb8ff098def565d70cf0980640b7a672461cac30e  ziMFLI_UserManual.pdf
```

Ignored files stay in this guest clone and are not included in committed changes
returned to the host. The source links above allow a separate checkout to create
its own local cache.
