// Lights up what belongs to the part of a picture under the pointer, after the
// lattice of Mecari's demo page (https://google.github.io/mecari/).

/** What a part lights up: `joined` are the curves that meet it. */
export interface Highlight {
  lit: Element[];
  joined: Element[];
}

/** Marks the elements of the pointed-at part's highlight with the classes `lit`
 *  and `joined`, and the picture with `has-joined`. With the pointer on no
 *  part, the focused one's. */
export function highlightParts(picture: SVGSVGElement, parts: Map<Element, () => Highlight>): void {
  let marked: Element[] = [];
  let pointed: Element | undefined;
  let focused: Element | undefined;

  const partOf = (target: EventTarget | null): Element | undefined => {
    let element = target as Element | null;
    while (element && element !== picture && !parts.has(element)) element = element.parentElement;
    return element && element !== picture ? element : undefined;
  };
  const update = () => {
    for (const element of marked) element.classList.remove("lit", "joined");
    const part = pointed ?? focused;
    const { lit, joined } = (part && parts.get(part)?.()) ?? { lit: [], joined: [] };
    for (const element of lit) element.classList.add("lit");
    for (const element of joined) element.classList.add("joined");
    picture.classList.toggle("has-joined", joined.length > 0);
    marked = [...lit, ...joined];
  };

  picture.addEventListener("pointerover", (event) => {
    const part = partOf(event.target);
    if (part === pointed) return;
    pointed = part;
    update();
  });
  picture.addEventListener("pointerleave", () => {
    pointed = undefined;
    update();
  });
  picture.addEventListener("focusin", (event) => {
    focused = partOf(event.target);
    update();
  });
  picture.addEventListener("focusout", () => {
    focused = undefined;
    update();
  });
}
