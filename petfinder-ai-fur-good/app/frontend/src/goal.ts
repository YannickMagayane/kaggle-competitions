const AMOUNTS = [10, 25, 50];
const MIN_PAYMENT = 5; // same as the server

type Money = { raised: number; goal: number };

export const goalReached = ({ raised, goal }: Money) => goal > 0 && raised >= goal;

/** Amounts to offer, never more than what is missing, except for the smallest payment. */
export function amounts({ raised, goal }: Money): number[] {
  const most = Math.max(goal - raised, MIN_PAYMENT);
  const fit = AMOUNTS.filter((a) => a < most);
  return fit.length < AMOUNTS.length ? [...fit, most] : fit;
}
