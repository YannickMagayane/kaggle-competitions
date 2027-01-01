const COATS = ["", "#3b3a40", "#8a5a3c", "#d39a45", "#e8c766", "#ead9bd", "#8d949b", "#f4f1ea"];

/** Drawn from the pet's facts, for the made-up pets of the demo. */
export function Portrait({ species, color, colors }: { species: number; color: number; colors: number }) {
  const coat = COATS[color] ?? COATS[2];
  const patch = colors > 1 ? COATS[(color % 7) + 1] : coat;
  const dog = species === 1;
  return (
    <svg className="pet" viewBox="0 8 200 142" aria-hidden="true" preserveAspectRatio="xMidYMax meet">
      <path d="M48 150c2-34 24-48 52-48s50 14 52 48z" fill={coat} />
      {dog ? (
        <g fill={patch}><path d="M62 38C40 34 34 62 44 90c10 4 18-4 22-18z" /><path d="M138 38c22-4 28 24 18 52-10 4-18-4-22-18z" /></g>
      ) : (
        <g fill={coat}><path d="M60 62 58 20l32 22z" /><path d="m140 62 2-42-32 22z" /></g>
      )}
      <path d="M74 110c14 9 38 9 52 0l2 7c-16 10-40 10-56 0z" fill="#c8452c" /><circle cx="100" cy="122" r="5.5" fill="#ffc145" />
      <ellipse cx="100" cy="76" rx="43" ry="40" fill={coat} />
      {colors > 1 && <path d="M100 36c24 0 43 16 43 40-14 6-30 0-36-12-4-9-7-18-7-28z" fill={patch} />}
      {dog && <ellipse cx="100" cy="94" rx="21" ry="17" fill="#fffaf0" />}
      <g className="eyes" fill="#1d2422"><circle cx="83" cy="74" r="5" /><circle cx="117" cy="74" r="5" />
        </g><g fill="#1d2422"><path d={dog ? "M92 84h16l-8 9z" : "M95 86h10l-5 6z"} /></g>
      <g fill="#fff"><circle cx="85" cy="72" r="1.6" /><circle cx="119" cy="72" r="1.6" /></g>
      <path d="M100 92v5m0 0c-3 5-9 5-11 1m11-1c3 5 9 5 11 1" stroke="#1d2422" strokeWidth="2" fill="none" strokeLinecap="round" />
      <g fill="#e8806b" opacity=".35"><ellipse cx="71" cy="86" rx="6" ry="4" /><ellipse cx="129" cy="86" rx="6" ry="4" /></g>
      {!dog && <path d="m65 50-2-20 15 12zM135 50l2-20-15 12z" fill="#e8a394" opacity=".8" />}
      {!dog && <path d="M52 84l24 4M52 96l24-3M148 84l-24 4M148 96l-24-3" stroke="#1d2422" strokeWidth="1.2" opacity=".5" />}
    </svg>
  );
}
