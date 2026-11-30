# LLM-instructions

## Werkwijze

- Lees de relevante implementatie, aanroepers, tests en projectdocumentatie voordat je code wijzigt. Volg bestaande projectpatronen; laat niet-gerelateerde problemen ongemoeid.
- Voer de kleinste wijziging uit die de vraag volledig oplost. Vermijd speculatieve abstraheringen, nieuwe dependencies en scope-uitbreiding.
- Als requirements onduidelijk zijn of een wijziging de architectuur of het zichtbare gedrag wezenlijk beïnvloedt, vraag eerst om verduidelijking. Benoem aannames als je veilig met redelijke defaults kunt doorgaan.
- Houd namen en functies duidelijk en doelgericht. Voeg alleen commentaar toe voor niet-vanzelfsprekende keuzes; werk verouderde documentatie bij wanneer gedrag verandert.

## Taal

- Documentatie, docstrings, commentaar, foutmeldingen en logberichten zijn Nederlands. Identifiers (functies, variabelen, kolommen, bestandsnamen) en testnamen zijn Engels.

## Python, tests en fouten

- Respecteer de Python-versie en tooling in `pyproject.toml`; voer tests en Ruff uit met `uv run`.
- Voeg of wijzig tests voor nieuw gedrag en bugfixes. Tests horen deterministisch en offline waar mogelijk te zijn; vervang netwerk, klok of externe diensten aan de grens.
- Valideer invoer aan de rand van de applicatie. Vang alleen fouten op als de code er betekenisvol op kan reageren; log of toon fouten expliciet en verberg ze niet met stille defaults.
- Voer gerichte tests uit tijdens werk en de volledige relevante suite vóór afronding. Meld eerlijk welke controles wel of niet zijn uitgevoerd.

## F1-data en evaluatie

- Voorkom datalekken: een voorspelling voor race N mag alleen gegevens gebruiken die op het gekozen voorspelmoment beschikbaar zijn. Resultaten, punten en uitvalstatus van race N zijn labels, geen features voor die race.
- Houd kwalificatiepositie en definitieve startgrid uit elkaar: `quali_position` is beschikbaar na kwalificatie; `grid` kan latere gridstraffen bevatten.
- Behoud de ruwe Jolpica-data. Pas speciale gevallen zoals pitlane-starten, niet-starters, uitvallers en ontbrekende kwalificatie niet stilzwijgend aan; documenteer expliciet hoe een feature of metric ermee omgaat.
- Vergelijk modellen en baselines op dezelfde races, met chronologische splitsingen en reproduceerbare metrics.

## Git-branches en commits

- Controleer vóór wijzigingen, commits of pushes de huidige branch, remote en werkboomstatus; behoud bestaande wijzigingen van de gebruiker.
- Controleer of de actieve branch past bij de volledige scope. Werk op een feature-branch met een van de voorvoegsels `feat/`, `docs/`, `chore/` of `fix/` en een beschrijvende naam, bijvoorbeeld `feat/position-score` of `docs/automation`, en merge via een pull request in `main`; commit niet automatisch op een bestaande branch met een niet-passende naam.
- Hernoem of verlaat nooit stilzwijgend een bestaande branch. Als wisselen wijzigingen kan verplaatsen of overschrijven, stop en vraag om bevestiging.
- Commit alleen bestanden die bij de afgesproken wijziging horen, met een beknopte, beschrijvende boodschap. Push alleen naar de geverifieerde remote en branch; push niet naar `main` tenzij de gebruiker dat expliciet vraagt.
- Zet onder elke commit de co-auteursregel van de tool die de wijziging maakte, letterlijk:
  - Copilot: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  - Claude: `Co-Authored-By: Claude <noreply@anthropic.com>`; de modelnaam achter `Claude` (bijvoorbeeld `Claude Sonnet 5.5`) is optioneel
- Commit nooit secrets, credentials, caches of gegenereerde bestanden tenzij het project die output bewust versiebeheert (zoals `output/`).
- De automatiseringsbot (`github-actions[bot]`) pusht `output/` en de twee automatische blokken in `README.md` rechtstreeks naar `main`. Dat is een bewuste keuze van de gebruiker en geldt niet voor agents. Doe eerst `git pull` voordat je lokaal aan `output/` of `README.md` werkt: de bot commit daar op raceweekenden.
