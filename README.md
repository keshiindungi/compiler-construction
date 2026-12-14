# Mini-lang Compiler

A multi-phase compiler for **Mini-lang** implemented from scratch in Python (using only the Python standard library) that performs lexical analysis, recursive-descent parsing to an Abstract Syntax Tree (AST), semantic checking, Three-Address Code (TAC) generation, basic-block/algebraic code optimization, and x86-64 NASM target code generation with native `win64` assembly and execution via MSYS2 UCRT64.

---

## Tools & Environment Used

* **Python 3 & `uv`**: Compiler implementation in `minilang_compiler.py` using standard library modules (`re`, `struct`, `subprocess`, `tempfile`, `dataclasses`) without third-party compiler frameworks such as LLVM, executed via `uv run minilang_compiler.py`.
* **MSYS2 (UCRT64) — NASM & GCC**: Provides `nasm` (`-f win64`) and `gcc` to assemble, link against the C runtime (`printf` and `scanf`), and run native x86-64 Windows executables (`C:\msys64\ucrt64\bin`).
* **Visual Studio Code & Windows PowerShell**: Used for editing code, configuring Windows `PATH`, and running compiler test suites.

---

## Language Specification & Grammar

**Mini-lang** supports:
* **Data types**: `int` (64-bit signed integer) and `float` (64-bit IEEE-754 double-precision floating-point).
* **Variables**: Declarations (`int y;`), declarations with initialization (`int x = 10;`), and assignments (`y = x * 2 + 0;`).
* **Arithmetic & relational operators**: `+`, `-`, `*`, `/` (including unary `+` and `-`), plus `<`, `<=`, `>`, `>=`, `==`, and `!=`.
* **I/O**: `read(ident);` and `write(expr);`.
* **Control flow**: `if (...) { ... }`, `if (...) { ... } else { ... }`, and `while (...) { ... }` loops inside `{ ... }` blocks.

```ebnf
program        := statement* EOF
statement      := var_decl | assignment | read_stmt | write_stmt
                | if_stmt | while_stmt | block
var_decl       := ("int" | "float") IDENT ("=" expr)? ";"
assignment     := IDENT "=" expr ";"
read_stmt      := "read" "(" IDENT ")" ";"
write_stmt     := "write" "(" expr ")" ";"
if_stmt        := "if" "(" expr ")" block ("else" block)?
while_stmt     := "while" "(" expr ")" block
block          := "{" statement* "}"
expr           := comparison
comparison     := additive (("<" | "<=" | ">" | ">=" | "==" | "!=") additive)*
additive       := multiplicative (("+" | "-") multiplicative)*
multiplicative := unary (("*" | "/") unary)*
unary          := ("+" | "-") unary | primary
primary        := INT | FLOAT | IDENT | "(" expr ")"
```

---

## High-to-Low-Level Transformation Walkthrough

1. **Lexical Analysis (`tokenize`)**: Scans source text into `Token(type, value, line)` items, skips whitespace and `//` comments, recognizes keywords (`int`, `float`, `if`, `else`, `while`, `read`, `write`), and records lexical errors (such as unexpected characters like `@`).
2. **Syntax Analysis (`Parser`)**: Uses a recursive-descent parser with precedence levels from `primary` up through `unary`, `multiplicative`, `additive`, and `comparison` to build an AST (`ProgramNode`, `VarDeclNode`, `AssignNode`, `ReadNode`, `WriteNode`, `IfNode`, `WhileNode`, `BlockNode`, `BinaryOpNode`, `UnaryOpNode`, `LiteralNode`, `VarRefNode`) with error synchronization.
3. **Semantic Analysis (`SemanticAnalyzer`)**: Builds the symbol table across scopes and checks for duplicate declarations, undeclared variables, uninitialized variable reads, and incompatible `float`-to-`int` assignments.
4. **Intermediate Code Generation (`TACGenerator`)**: Translates the AST into Three-Address Code (`TACInstr`) using temporaries (`t1`, `t2`, ...) and labels (`L1`, `L2`, ...), inserting `CAST_FLOAT` when an `int` expression is assigned to a `float` variable.
5. **Code Optimization (`optimize_tac`)**: Applies constant folding and algebraic simplification (such as `+ 0`, `- 0`, `* 1`), basic-block copy propagation, and dead temporary elimination, reporting optimization notes alongside original and optimized TAC.
6. **Target Code Generation & Execution (`generate_nasm_x86_64`, `try_assemble_nasm`, `run_tac_interpreter`)**: Emits x86-64 NASM assembly targeting `win64` (Microsoft x64 calling convention using `rcx`, `rdx`, and `xmm1` with 48-byte stack allocation including shadow space, integer `qword` operations, and SSE2 `mulsd`/`movsd` floating-point operations), assembles with `nasm -f win64`, links with `gcc`, runs the resulting executable, and verifies results against the TAC interpreter.

### Walkthrough Example: `y = x * 2 + 0;` (with `x = 10`, `y: int`)
* **AST**: `Assign(y)` containing `BinOp(+)` over `BinOp(*)` (`VarRef(x)`, `Literal(2 : int)`) and `Literal(0 : int)`.
* **Original TAC**:
  ```text
  t1 = x * 2
  t2 = t1 + 0
  y = t2
  ```
* **Optimized TAC**:
  ```text
  t1 = 10 * 2
  y = t1
  ```
  (`t1 + 0 -> t1` is simplified, `t1` is copy-propagated, and dead temporary `t2` is eliminated.)
* **NASM x86-64 (`win64`)**: Evaluates `10 * 2` with `imul rax, rbx`, stores into `[rel t1]`, and copies into `[rel y]`.

---

## Optimization Comparison

| Test Program | Original TAC | Optimized TAC | Optimizations Applied |
| :--- | :--- | :--- | :--- |
| **Declarations, Arithmetic, If-Else, While & Float** | 27 instructions (`t1`–`t7`) | 26 instructions (`t2` removed) | Algebraic simplification (`t1 + 0 -> t1`), copy propagation (`t1`, `y`, `t3`, `t4`), dead temporary elimination (`t2`) |
| **Read/Write with If-Else & While Loop (`n = 5`)** | 19 instructions (`t1`–`t4`) | 19 instructions (`t1`–`t4`) | None triggered on runtime loop/I/O statements; TAC preserved |

---

## Native Test Results

| Test Case | Behavior Verified | TAC Output | Native NASM (`win64`) + GCC Result |
| :--- | :--- | :--- | :--- |
| **Declarations, Arithmetic, If-Else, While & Float** | `y = 20 > 15` (`100`), loop sum `1..4` (`10`), `total_cost = 4.5 * 3.0` (`13.5`) | `['100', '10', '13.5']` | Assembled & ran natively; output `['100', '10', '13.5']` |
| **Read/Write with If-Else & While Loop (`n = 5`)** | Reads `5`, accumulates `1..5` (`15`), `acc >= 10` prints `15` | `['15']` | Assembled & ran natively; output `['15']` |
| **Error Detection (Lexical & Semantic)** | Reports `@` (line 6), `float` to `int` in `bad` (line 4), undeclared `undeclared_var` (line 5); aborts before codegen | Aborted before codegen | Not invoked (aborted after semantic analysis) |
| **Error Detection (Syntax Error)** | Reports missing `;` after `int z = 10` before `write(z);` (line 3); aborts before codegen | Aborted before codegen | Not invoked (aborted after semantic check) |

---

## How to Run

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
nasm --version
gcc --version
uv run minilang_compiler.py
```