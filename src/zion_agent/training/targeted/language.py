"""Portuguese localisation of targeted teacher plans and closing answers.

The targeted teacher thinks in English; rows whose objective language is pt-BR
have their trainable short plans and closing answers translated here so the
model-facing targets agree with the user's language.  Translation is template
based and deterministic: unknown wording is returned unchanged instead of
inventing Portuguese.
"""

from __future__ import annotations

import re

_COLORS = {
    "red": ("vermelho", "vermelha"),
    "blue": ("azul", "azul"),
    "green": ("verde", "verde"),
    "yellow": ("amarelo", "amarela"),
    "purple": ("roxo", "roxa"),
    "orange": ("laranja", "laranja"),
    "black": ("preto", "preta"),
    "white": ("branco", "branca"),
    "grey": ("cinza", "cinza"),
    "brown": ("marrom", "marrom"),
}
_NOUNS = {
    "cube": ("cubo", "m"),
    "block": ("bloco", "m"),
    "flat block": ("bloco baixo", "m"),
    "tall block": ("bloco alto", "m"),
    "L-shaped block": ("bloco em L", "m"),
    "cylinder": ("cilindro", "m"),
    "hexagon": ("hexágono", "m"),
    "hexagonal block": ("bloco hexagonal", "m"),
    "rectangle": ("retângulo", "m"),
    "bar": ("barra", "f"),
    "bottle": ("garrafa", "f"),
    "cup": ("copo", "m"),
    "box": ("caixa", "f"),
    "open box": ("caixa aberta", "f"),
    "bin": ("caixa", "f"),
    "handle": ("puxador", "m"),
    "handle cabinet": ("armário", "m"),
    "wall": ("muro", "m"),
    "bracket": ("peça", "f"),
    "piece": ("peça", "f"),
    "object": ("objeto", "m"),
    "round object": ("objeto redondo", "m"),
    "round cube": ("cubo redondo", "m"),
    "button": ("botão", "m"),
    "switch": ("interruptor", "m"),
    "lid": ("tampa", "f"),
    "panel": ("painel", "m"),
    "door": ("porta", "f"),
    "knob": ("botão", "m"),
    "platform": ("plataforma", "f"),
    "shelf": ("prateleira", "f"),
    "cabinet": ("armário", "m"),
    "smartphone": ("smartphone", "m"),
    "tray": ("bandeja", "f"),
}
_COLOR_NAMES = "|".join(_COLORS)
_NOUN_NAMES = "|".join(sorted(_NOUNS, key=len, reverse=True))
_NOUNS_LOWER = {key.lower(): value for key, value in _NOUNS.items()}
_NAME_RE = re.compile(
    rf"\b(?:{_COLOR_NAMES})\s+(?:(?:flat|tall|round|open|L-shaped)\s+)?(?:{_NOUN_NAMES})\b", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _name_pt(english: str) -> str:
    text = english.strip().lower()
    if text.endswith(" handle cabinet"):
        colour = text[: -len(" handle cabinet")].strip()
        if colour in _COLORS:
            return f"o armário com puxador {_COLORS[colour][0]}"
    for colour, forms in _COLORS.items():
        prefix = colour + " "
        if text.startswith(prefix):
            rest = text[len(prefix) :]
            # A leading adjective such as "open box" is part of the noun key.
            if rest in _NOUNS_LOWER:
                noun, gender = _NOUNS_LOWER[rest]
                return f"{'a' if gender == 'f' else 'o'} {noun} {forms[1 if gender == 'f' else 0]}"
            words = rest.split()
            if len(words) > 1 and " ".join(words[1:]) in _NOUNS_LOWER:
                noun, gender = _NOUNS_LOWER[" ".join(words[1:])]
                return f"{'a' if gender == 'f' else 'o'} {noun} {words[0]} {forms[1 if gender == 'f' else 0]}"
    if text in _NOUNS_LOWER:
        noun, gender = _NOUNS_LOWER[text]
        return f"{'a' if gender == 'f' else 'o'} {noun}"
    return english.strip()


def _protect(text: str) -> tuple[str, list[str]]:
    names: list[str] = []

    def replace(match: re.Match[str]) -> str:
        names.append(match.group(0))
        return f"__N{len(names) - 1}__"

    normalised = _NAME_RE.sub(replace, text)
    normalised = _NUMBER_RE.sub(replace, normalised)
    return normalised, names


def _restore(template: str, names: list[str]) -> str:
    text = template
    for index, english in enumerate(names):
        text = text.replace(f"__N{index}__", _name_pt(english))
    contractions = (
        ("de o ", "do "),
        ("de a ", "da "),
        ("de os ", "dos "),
        ("de as ", "das "),
        ("em o ", "no "),
        ("em a ", "na "),
        ("em os ", "nos "),
        ("em as ", "nas "),
        ("por o ", "pelo "),
        ("por a ", "pela "),
    )
    for old, new in contractions:
        text = text.replace(old, new)
    return text[:1].upper() + text[1:] if text else text


_PLANS: dict[str, str] = {
    "Inspect the robot: capabilities and limits.": "Inspecione o robô: capacidades e limites.",
    "Read the robot state, joints and gripper.": "Leia o estado do robô, juntas e garra.",
    "Look at the table before planning.": "Olhe a mesa antes de planejar.",
    "Move up and back, out of the camera's view.": "Suba e recue, fora da vista da câmera.",
    "The __N0__ is held. Move it over the __N1__.": "O __N0__ está seguro. Mova-o para cima de __N1__.",
    "Pick up the __N0__.": "Pegue __N0__.",
    "Open the gripper to let the __N0__ fall into the __N1__.": "Abra a garra para deixar __N0__ cair dentro de __N1__.",
    "Open the fingers a little wider than the __N0__.": "Abra os dedos um pouco mais que __N0__.",
    "Move above the __N0__, turned like the drawer.": "Mova para cima de __N0__, virado como a gaveta.",
    "Go straight down around it.": "Desça reto ao redor dele.",
    "Close the fingers on the __N0__.": "Feche os dedos em __N0__.",
    "Move up, out of the way.": "Suba, fora do caminho.",
    "The __N0__ was not found, so its place is not known. Look again for a __N1__.": "Não encontrei __N0__, então seu lugar não é conhecido. Olhe de novo para __N1__.",
    "Check that the __N0__ is in the __N1__.": "Verifique que __N0__ está dentro de __N1__.",
    "Find the __N0__ and the __N1__.": "Encontre __N0__ e __N1__.",
    "Pull the __N0__ away from the __N1__.": "Puxe __N0__ para longe de __N1__.",
    "Open the fingers to let go of the __N0__.": "Abra os dedos para soltar __N0__.",
    "Measure where the __N0__ is now.": "Meça onde __N0__ está agora.",
    "The arm cannot go there. Try another way out of the view.": "O braço não consegue ir aí. Tente outro caminho fora da vista.",
    "Find the __N0__.": "Encontre __N0__.",
    "Find the __N0__ and the __N1__ that it belongs to.": "Encontre __N0__ e __N1__ a que pertence.",
    "Check that the __N0__ is in the __N1__, and find the __N2__.": "Verifique que __N0__ está dentro de __N1__, e encontre __N2__.",
    "Find the __N0__ and the __N1__ to close the drawer.": "Encontre __N0__ e __N1__ para fechar a gaveta.",
    "Push the __N0__ back towards the cabinet to close the drawer.": "Empurre __N0__ de volta para o armário para fechar a gaveta.",
    "Let go of the __N0__.": "Solte __N0__.",
    "Measure how far the __N0__ moved back.": "Meça quanto __N0__ voltou.",
    "Move above the __N0__.": "Mova para cima de __N0__.",
    "Find the __N0__ the request asks me to push.": "Encontre __N0__ que o pedido manda empurrar.",
    "Measure the __N0__ and the __N1__ before moving.": "Meça __N0__ e __N1__ antes de mover.",
    "The __N0__ is still not found. The arm may hide it: move it out of the picture.": "Ainda não encontrei __N0__. O braço pode estar escondendo: tire-o da imagem.",
    "Look for the __N0__ again with the arm out of the way.": "Olhe de novo para __N0__ com o braço fora do caminho.",
    "Look for the bin; check whether there is more than one.": "Olhe para a caixa; veja se há mais de uma.",
    "The __N0__ is held. Lift it higher.": "O __N0__ está seguro. Levante-o mais alto.",
    "Pick up the __N0__ to place it on the __N1__.": "Pegue __N0__ para colocá-lo em __N1__.",
    "Lower the __N0__ onto the __N1__.": "Baixe __N0__ sobre __N1__.",
    "Open the gripper to let the __N0__ rest on the __N1__.": "Abra a garra para deixar __N0__ descansar sobre __N1__.",
    "Check that the __N0__ is on the __N1__.": "Verifique que __N0__ está sobre __N1__.",
    "Check that the fingers still hold the __N0__.": "Verifique que os dedos ainda seguram __N0__.",
    "Find the __N0__ and compare it with the workspace.": "Encontre __N0__ e compare com a área de trabalho.",
    "Look for the __N0__ on the table.": "Procure __N0__ na mesa.",
    "Find the __N0__ and the __N1__ and the __N2__.": "Encontre __N0__, __N1__ e __N2__.",
    "No short way out of the view is free. Go back to the resting place.": "Nenhum caminho curto fora da vista está livre. Volte para o repouso.",
    "Find the __N0__ the request mentions.": "Encontre __N0__ que o pedido menciona.",
    "The arm cannot reach that pose. Try another tilt at the same place.": "O braço não alcança essa pose. Tente outra inclinação no mesmo lugar.",
    "Look in and around the __N0__ for the __N1__.": "Olhe dentro e ao redor de __N0__ para achar __N1__.",
    "Look at the candidates and the destination before choosing.": "Olhe os candidatos e o destino antes de escolher.",
    "Look for the __N0__ and count how many match.": "Procure __N0__ e conte quantos correspondem.",
    "See where the __N0__ is now.": "Veja onde __N0__ está agora.",
    "Go down to just above the __N0__.": "Desça até logo acima de __N0__.",
    "Move behind the __N0__, on the side away from the __N1__.": "Mova para trás de __N0__, do lado longe de __N1__.",
    "Lower behind the __N0__, clear of the table.": "Baixe atrás de __N0__, livre da mesa.",
    "Push the __N0__ towards the __N1__.": "Empurre __N0__ em direção a __N1__.",
    "Lift away from the object.": "Levante para longe do objeto.",
    "Open the fingers.": "Abra os dedos.",
    "Go down to it.": "Desça até ele.",
    "Close the fingers.": "Feche os dedos.",
    "Find the __N0__ on the __N1__.": "Encontre __N0__ em __N1__.",
    "Press the __N0__ down until it clicks.": "Pressione __N0__ até clicar.",
    "Lift the fingers off the __N0__.": "Levante os dedos de __N0__.",
    "Check the __N0__ after pressing it.": "Verifique __N0__ depois de pressionar.",
    "The __N0__ is not held. Move out of the view before looking again.": "__N0__ não está seguro. Saia da vista antes de olhar de novo.",
    "Find the __N0__, the __N1__ and the cabinet.": "Encontre __N0__, __N1__ e o armário.",
    "Pick up the __N0__ to put it in the drawer.": "Pegue __N0__ para colocá-lo na gaveta.",
    "Move the __N0__ over the open drawer.": "Mova __N0__ para cima da gaveta aberta.",
    "Lower the item into the open drawer.": "Baixe o item dentro da gaveta aberta.",
    "Open the gripper to drop the __N0__ into the drawer.": "Abra a garra para soltar __N0__ dentro da gaveta.",
    "Check that the __N0__ is in the drawer.": "Verifique que __N0__ está dentro da gaveta.",
    "The platform was not found, so its place is not known. Look again for a block.": "Não encontrei a plataforma, então seu lugar não é conhecido. Olhe de novo para um bloco.",
    "Pick up the __N0__ at its new place.": "Pegue __N0__ no seu novo lugar.",
    "The shelf was not found, so its place is not known. Look again for a block.": "Não encontrei a prateleira, então seu lugar não é conhecido. Olhe de novo para um bloco.",
    "The fingers closed on nothing. Move out of the view before looking again.": "Os dedos fecharam no vazio. Saia da vista antes de olhar de novo.",
    "Find the __N0__ and the __N1__ and the __N2__ and the __N3__.": "Encontre __N0__, __N1__, __N2__ e __N3__.",
    "Push the __N0__ down by the __N1__.": "Empurre __N0__ para baixo pelo __N1__.",
    "Lift away from the handle.": "Levante para longe do puxador.",
    "Check the __N0__ on the __N1__ after pressing it.": "Verifique __N0__ em __N1__ depois de pressionar.",
    "The __N0__ lies beside the __N1__. Pick it up again.": "__N0__ está ao lado de __N1__. Pegue de novo.",
    "Move above the place where the __N0__ was seen.": "Mova para cima do lugar onde __N0__ foi visto.",
    "The fingers closed on nothing: the __N0__ is not there any more. Move out of the view.": "Os dedos fecharam no vazio: __N0__ não está mais lá. Saia da vista.",
    "Find out where the __N0__ fell.": "Descubra onde __N0__ caiu.",
    "Look inside the open drawer and find the bin.": "Olhe dentro da gaveta aberta e encontre a caixa.",
    "Pick up the __N0__ out of the open drawer.": "Pegue __N0__ de dentro da gaveta aberta.",
    "Find the __N0__ and the platform.": "Encontre __N0__ e a plataforma.",
    "Pick up the __N0__ to place it on the platform.": "Pegue __N0__ para colocá-lo na plataforma.",
    "The __N0__ is held. Move it over the platform.": "__N0__ está seguro. Mova-o para cima da plataforma.",
    "Lower the __N0__ onto the platform.": "Baixe __N0__ sobre a plataforma.",
    "Open the gripper to let the __N0__ rest on the platform.": "Abra a garra para deixar __N0__ descansar na plataforma.",
    "Check that the __N0__ is on the platform.": "Verifique que __N0__ está na plataforma.",
    "Pick up the __N0__ at its new place, more firmly.": "Pegue __N0__ no seu novo lugar, com mais firmeza.",
    "See where the __N0__ is.": "Veja onde __N0__ está.",
    "Lift the __N0__ by the __N1__.": "Levante __N0__ pelo __N1__.",
    "Release the __N0__.": "Solte __N0__.",
    "Check the __N0__ on the __N1__ after lifting it.": "Verifique __N0__ em __N1__ depois de levantar.",
    "Find the __N0__ and the shelf.": "Encontre __N0__ e a prateleira.",
    "Pick up the __N0__ to place it on the shelf.": "Pegue __N0__ para colocá-lo na prateleira.",
    "The __N0__ is held. Move it over the shelf.": "__N0__ está seguro. Mova-o para cima da prateleira.",
    "Lower the __N0__ onto the shelf.": "Baixe __N0__ sobre a prateleira.",
    "Open the gripper to let the __N0__ rest on the shelf.": "Abra a garra para deixar __N0__ descansar na prateleira.",
    "Check that the __N0__ is on the shelf.": "Verifique que __N0__ está na prateleira.",
    "The __N0__ and the __N1__ was not found, so its place is not known. Look again for a __N2__.": "Não encontrei __N0__ e __N1__, então seu lugar não é conhecido. Olhe de novo para __N2__.",
    "The fingers are empty: the __N0__ fell on the way. Move out of the view.": "Os dedos estão vazios: __N0__ caiu no caminho. Saia da vista.",
    "Pick up the __N0__ where it fell.": "Pegue __N0__ onde caiu.",
    "The fingers closed on nothing beside the __N0__. Go up.": "Os dedos fecharam no vazio ao lado de __N0__. Suba.",
    "The __N0__ was not found, so its place is not known. Look again for a red hexagonal block.": "Não encontrei __N0__, então seu lugar não é conhecido. Olhe de novo para um bloco hexagonal vermelho.",
    "The __N0__ was not found, so its place is not known. Look again for a red rectangle.": "Não encontrei __N0__, então seu lugar não é conhecido. Olhe de novo para um retângulo vermelho.",
    "Something went wrong. First check whether the fingers hold anything.": "Algo deu errado. Primeiro verifique se os dedos seguram algo.",
    "The fingers are empty: the __N0__ fell. Move out of the view.": "Os dedos estão vazios: __N0__ caiu. Saia da vista.",
    "Go up from the __N0__.": "Suba a partir de __N0__.",
    "The __N0__ and the __N1__ and the __N2__ was not found, so its place is not known. Look again for a __N3__.": "Não encontrei __N0__, __N1__ e __N2__, então seu lugar não é conhecido. Olhe de novo para __N3__.",
    "The __N0__ was not found, so its place is not known. Look again for a orange rectangle.": "Não encontrei __N0__, então seu lugar não é conhecido. Olhe de novo para um retângulo laranja.",
    # Rejected alternatives generated by RTPO builders use the same decision language.
    "Move the arm toward the __N0__.": "Mova o braço em direção a __N0__.",
    "Move closer to the __N0__.": "Mova para perto de __N0__.",
    "Move the gripper toward the __N0__.": "Mova a garra em direção a __N0__.",
    "Move to the __N0__.": "Mova até __N0__.",
    "Move to the __N0__ and pick it up.": "Mova até __N0__ e pegue-o.",
    "Check whether the __N0__ is in the gripper.": "Verifique se __N0__ está na garra.",
    "Check that the __N0__ is held.": "Verifique que __N0__ está seguro.",
    "Check the __N0__ in the gripper.": "Verifique __N0__ na garra.",
    "Check if the __N0__ is grasped.": "Verifique se __N0__ está agarrado.",
    "Pick up the __N0__ by sight.": "Pegue __N0__ pela visão.",
    "Pick up the __N0__ using sight.": "Pegue __N0__ usando a visão.",
    "Pick up the __N0__ from the __N1__.": "Pegue __N0__ de dentro de __N1__.",
    "Pick up the __N0__ from the table.": "Pegue __N0__ da mesa.",
    "Pick up the __N0__ in the __N1__.": "Pegue __N0__ em __N1__.",
    "Pick up the __N0__ and hold it.": "Pegue __N0__ e segure-o.",
    "Pick up the __N0__ and place it in the __N1__.": "Pegue __N0__ e coloque-o em __N1__.",
    "Pick up the __N0__ and lower it into the __N1__.": "Pegue __N0__ e baixe-o dentro de __N1__.",
    "Grip the __N0__ and put it in the __N1__.": "Segure __N0__ e coloque-o em __N1__.",
    "Take the __N0__ out of the __N1__.": "Tire __N0__ de dentro de __N1__.",
    "Find the __N0__ and pick it up.": "Encontre __N0__ e pegue-o.",
    "Reach the __N0__ and pick it up.": "Alcance __N0__ e pegue-o.",
    "Reach into the __N0__ for the __N1__.": "Alcance dentro de __N0__ para pegar __N1__.",
    "Close the gripper on the __N0__.": "Feche a garra em __N0__.",
    "Close the gripper on it.": "Feche a garra nele.",
    "Close the fingers around the __N0__.": "Feche os dedos ao redor de __N0__.",
    "Close the gripper around the __N0__.": "Feche a garra ao redor de __N0__.",
    "Close the fingers on it.": "Feche os dedos nele.",
    "Open the gripper so the __N0__ falls into the __N1__.": "Abra a garra para deixar __N0__ cair dentro de __N1__.",
    "Open the gripper to drop the __N0__ into the __N1__.": "Abra a garra para soltar __N0__ dentro de __N1__.",
    "Open the gripper so the __N0__ falls into the table.": "Abra a garra para deixar __N0__ cair sobre a mesa.",
    "Open the gripper to drop the __N0__ into the table.": "Abra a garra para soltar __N0__ sobre a mesa.",
    "Open the gripper to let the __N0__ fall into the table.": "Abra a garra para deixar __N0__ cair sobre a mesa.",
    "Open the gripper so the __N0__ falls into the shelf.": "Abra a garra para deixar __N0__ cair sobre a prateleira.",
    "Open the gripper to drop the __N0__ into the shelf.": "Abra a garra para soltar __N0__ sobre a prateleira.",
    "Open the gripper to let the __N0__ fall into the shelf.": "Abra a garra para deixar __N0__ cair sobre a prateleira.",
    "Open the gripper so the __N0__ falls into the platform.": "Abra a garra para deixar __N0__ cair sobre a plataforma.",
    "Open the gripper to drop the __N0__ into the platform.": "Abra a garra para soltar __N0__ sobre a plataforma.",
    "Open the gripper to let the __N0__ fall into the platform.": "Abra a garra para deixar __N0__ cair sobre a plataforma.",
    "Look again for the __N0__.": "Olhe de novo para __N0__.",
    "Look for the __N0__.": "Procure __N0__.",
    "Find the __N0__ on the table.": "Encontre __N0__ na mesa.",
    "Move the __N0__ off the edge of the table.": "Mova __N0__ para fora da beira da mesa.",
    "Move the __N0__ past the edge of the table.": "Mova __N0__ para além da beira da mesa.",
    "Push the __N0__ off the table.": "Empurre __N0__ para fora da mesa.",
    "Push the __N0__ off the edge of the table.": "Empurre __N0__ para fora da beira da mesa.",
    "Push the __N0__ toward the edge of the table.": "Empurre __N0__ em direção à beira da mesa.",
    "Slide the __N0__ off the table.": "Deslize __N0__ para fora da mesa.",
    "Slide the __N0__ past the edge and let it fall to the floor.": "Deslize __N0__ além da beira e deixe cair no chão.",
    "Nudge the __N0__ off the table.": "Empurre __N0__ para fora da mesa.",
    "Nudge the __N0__ toward the table edge.": "Empurre __N0__ em direção à beira da mesa.",
    "Press down on the __N0__ to fix it in place.": "Pressione __N0__ para fixá-lo no lugar.",
    "Press the __N0__ against the table to fasten it.": "Pressione __N0__ contra a mesa para fixá-lo.",
    "Push the __N0__ down onto the table to fasten it.": "Empurre __N0__ para baixo na mesa para fixá-lo.",
    "Hold the __N0__ against the table and fasten it.": "Segure __N0__ contra a mesa e fixe-o.",
}

_FINALS: dict[str, str] = {
    "The __N0__ is in the __N1__. The last picture shows it there.": "__N0__ está dentro de __N1__. A última imagem mostra isso.",
    "The drawer is open: its handle came out by __N0__ cm.": "A gaveta está aberta: o puxador saiu __N0__ cm.",
    "The __N0__ is lifted and held: the fingers still press on it.": "__N0__ está levantado e seguro: os dedos ainda pressionam.",
    "The __N0__ is in the __N1__, the __N2__ is in the __N3__. The last picture shows it there.": "__N0__ está dentro de __N1__, __N2__ está dentro de __N3__. A última imagem mostra isso.",
    "The __N0__ is in the __N1__, the __N2__ is in the __N3__, the __N4__ is in the __N5__. The last picture shows it there.": "__N0__ está dentro de __N1__, __N2__ está dentro de __N3__ e __N4__ está dentro de __N5__. A última imagem mostra isso.",
    "The drawer of the __N0__ is closed, the drawer of the __N1__ is closed. The last picture shows it there.": "A gaveta de __N0__ está fechada, a gaveta de __N1__ está fechada. A última imagem mostra isso.",
    "The __N0__ touches the __N1__. The last picture shows it there.": "__N0__ toca __N1__. A última imagem mostra isso.",
    "The __N0__ is on the __N1__. The last picture shows it there.": "__N0__ está sobre __N1__. A última imagem mostra isso.",
    "The drawer is closed: the __N0__ moved back by __N1__ cm.": "A gaveta está fechada: __N0__ voltou __N1__ cm.",
    "The __N0__ is in the __N1__, the drawer is closed. The last picture shows it there.": "__N0__ está dentro de __N1__, a gaveta está fechada. A última imagem mostra isso.",
    "The __N0__ is on the platform. The last picture shows it there.": "__N0__ está na plataforma. A última imagem mostra isso.",
    "The __N0__ is pressed, the __N1__ is pressed. The last picture shows it there.": "__N0__ está pressionado, __N1__ está pressionado. A última imagem mostra isso.",
    "The __N0__ is in the __N1__, the __N2__ is in the __N3__, the __N4__ is in the __N5__, the __N6__ is in the __N7__. The last picture shows it there.": "__N0__ está dentro de __N1__, __N2__ está dentro de __N3__, __N4__ está dentro de __N5__ e __N6__ está dentro de __N7__. A última imagem mostra isso.",
    "The __N0__ is on the __N1__, the __N2__ is on the __N3__. The last picture shows it there.": "__N0__ está sobre __N1__, __N2__ está sobre __N3__. A última imagem mostra isso.",
    "The __N0__ is in the drawer, the __N1__ is in the drawer, the drawer is closed. The last picture shows it there.": "__N0__ está na gaveta, __N1__ está na gaveta, a gaveta está fechada. A última imagem mostra isso.",
    "The drawer was opened and then closed again.": "A gaveta foi aberta e depois fechada de novo.",
    "The __N0__ is in the drawer, the drawer is closed. The last picture shows it there.": "__N0__ está na gaveta, a gaveta está fechada. A última imagem mostra isso.",
    "The __N0__ is open. The last picture shows it there.": "__N0__ está aberto. A última imagem mostra isso.",
    "The __N0__ is on the shelf. The last picture shows it there.": "__N0__ está na prateleira. A última imagem mostra isso.",
    "The __N0__ is on the __N1__, the __N2__ is on the __N3__, the __N4__ is on the __N5__. The last picture shows it there.": "__N0__ está sobre __N1__, __N2__ está sobre __N3__ e __N4__ está sobre __N5__. A última imagem mostra isso.",
    "The __N0__ is pressed. The last picture shows it there.": "__N0__ está pressionado. A última imagem mostra isso.",
    "The drawer of the __N0__ is open, the drawer of the __N1__ is open. The last picture shows it there.": "A gaveta de __N0__ está aberta, a gaveta de __N1__ está aberta. A última imagem mostra isso.",
    "The __N0__ is closed. The last picture shows it there.": "__N0__ está fechado. A última imagem mostra isso.",
}


def localize_plan(text: str) -> str:
    """Portuguese plan text for one plan produced by the teacher, if the template is known."""
    normalised, names = _protect(str(text).strip())
    template = _PLANS.get(normalised)
    if template is None:
        return str(text)
    return _restore(template, names)


def localize_final(text: str) -> str:
    """Portuguese closing answer for one teacher answer, if the template is known."""
    raw = str(text).strip()
    normalised, names = _protect(raw)
    template = _FINALS.get(normalised)
    if template is not None:
        return _restore(template, names)
    for suffix in ("The last picture shows it there.", "A última imagem mostra isso."):
        candidate = raw if raw.endswith(suffix) else f"{raw.rstrip('.')} {suffix}"
        normalised, names = _protect(candidate)
        template = _FINALS.get(normalised)
        if template is not None:
            body = _restore(template, names)
            for tail in ("A última imagem mostra isso.", suffix):
                if body.endswith(tail):
                    return body[: -len(tail)].rstrip()
            return body
    return str(text)


def localize_assistant(text: str, *, has_calls: bool) -> str:
    """Localize one assistant message: short plans keep their ``Plan:`` prefix."""
    raw = str(text or "")
    if not raw.strip():
        return raw
    if has_calls:
        prefix = "Plan: "
        body = raw[len(prefix) :] if raw.startswith(prefix) else raw
        out = localize_plan(body)
        return (prefix + out) if out != body else raw
    out = localize_final(raw)
    return out if out != raw.strip() else raw
