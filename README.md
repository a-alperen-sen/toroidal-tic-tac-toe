# Toroidal tic-tac-toe

4×4 tic-tac-toe on the torus (ℤ/4ℤ)²: rows and columns wrap around, so a line is any four cells
{p + kv : k = 0..3} whose step v has order 4. The six direction classes (rows, columns, both
diagonals, slopes 2 and 1/2) give 24 lines. Solved by minimax: the first player has a forced win.

Play against the optimal opponent, in C or in Python:

```sh
cc -O2 -o ttt4 ttt4.c && ./ttt4
python3 play.py
```
