import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

class CompilerError(Exception):
    def __init__(self, phase: str, message: str, line: Optional[int] = None):
        self.phase = phase
        self.message = message
        self.line = line
        loc = f" (line {line})" if line is not None else ""
        super().__init__(f"[{phase} Error{loc}] {message}")

# 1. LEXICAL ANALYSIS

@dataclass
class Token:
    type: str
    value: str
    line: int


TOKEN_SPEC = [
    ("SKIP",     r"[ \t\r]+"),
    ("NEWLINE",  r"\n"),
    ("COMMENT",  r"//[^\n]*"),
    ("FLOAT",    r"\d+\.\d+"),
    ("INT",      r"\d+"),
    ("LE",       r"<="),
    ("GE",       r">="),
    ("EQ",       r"=="),
    ("NE",       r"!="),
    ("LT",       r"<"),
    ("GT",       r">"),
    ("ASSIGN",   r"="),
    ("PLUS",     r"\+"),
    ("MINUS",    r"-"),
    ("MUL",      r"\*"),
    ("DIV",      r"/"),
    ("LPAREN",   r"\("),
    ("RPAREN",   r"\)"),
    ("LBRACE",   r"\{"),
    ("RBRACE",   r"\}"),
    ("SEMI",     r";"),
    ("IDENT",    r"[A-Za-z_][A-Za-z0-9_]*"),
    ("MISMATCH", r"."),
]

KEYWORDS = {
    "int": "KW_INT",
    "float": "KW_FLOAT",
    "if": "KW_IF",
    "else": "KW_ELSE",
    "while": "KW_WHILE",
    "read": "KW_READ",
    "write": "KW_WRITE",
}

MASTER_REGEX = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC))


def tokenize(source: str) -> Tuple[List[Token], List[CompilerError]]:
    tokens: List[Token] = []
    errors: List[CompilerError] = []
    line = 1

    for match in MASTER_REGEX.finditer(source):
        kind = match.lastgroup
        lexeme = match.group()

        if kind == "NEWLINE":
            line += 1
        elif kind in ("SKIP", "COMMENT"):
            continue
        elif kind == "IDENT":
            tok_type = KEYWORDS.get(lexeme, "IDENT")
            tokens.append(Token(tok_type, lexeme, line))
        elif kind == "MISMATCH":
            errors.append(CompilerError("Lexical", f"Unexpected character '{lexeme}'", line))
        else:
            tokens.append(Token(kind, lexeme, line))

    tokens.append(Token("EOF", "<EOF>", line))
    return tokens, errors

@dataclass
class ASTNode:
    line: int


@dataclass
class ProgramNode(ASTNode):
    statements: List[ASTNode]


@dataclass
class VarDeclNode(ASTNode):
    var_type: str
    name: str
    init_expr: Optional["ExprNode"] = None


@dataclass
class AssignNode(ASTNode):
    name: str
    expr: "ExprNode"


@dataclass
class ReadNode(ASTNode):
    name: str


@dataclass
class WriteNode(ASTNode):
    expr: "ExprNode"


@dataclass
class BlockNode(ASTNode):
    statements: List[ASTNode]


@dataclass
class IfNode(ASTNode):
    condition: "ExprNode"
    then_branch: BlockNode
    else_branch: Optional[BlockNode] = None


@dataclass
class WhileNode(ASTNode):
    condition: "ExprNode"
    body: BlockNode


@dataclass
class ExprNode(ASTNode):
    inferred_type: Optional[str] = field(default=None, init=False)


@dataclass
class LiteralNode(ExprNode):
    value: Any
    lit_type: str


@dataclass
class VarRefNode(ExprNode):
    name: str


@dataclass
class UnaryOpNode(ExprNode):
    op: str
    operand: ExprNode


@dataclass
class BinaryOpNode(ExprNode):
    op: str
    left: ExprNode
    right: ExprNode


class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0
        self.errors: List[CompilerError] = []

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.current
        if tok.type != "EOF":
            self.pos += 1
        return tok

    def match(self, *types: str) -> bool:
        if self.current.type in types:
            self.advance()
            return True
        return False

    def expect(self, tok_type: str, msg: str) -> Optional[Token]:
        if self.current.type == tok_type:
            return self.advance()
        self.errors.append(
            CompilerError("Syntax", f"{msg}; found '{self.current.value}' ({self.current.type})", self.current.line)
        )
        return None

    def synchronize(self):
        while self.current.type not in ("SEMI", "RBRACE", "EOF"):
            self.advance()
        if self.current.type == "SEMI":
            self.advance()

    def parse(self) -> ProgramNode:
        stmts: List[ASTNode] = []
        while self.current.type != "EOF":
            stmt = self.parse_statement()
            if stmt is not None:
                stmts.append(stmt)
        return ProgramNode(line=1, statements=stmts)

    def parse_statement(self) -> Optional[ASTNode]:
        tok = self.current
        if tok.type in ("KW_INT", "KW_FLOAT"):
            return self.parse_var_decl()
        if tok.type == "KW_IF":
            return self.parse_if()
        if tok.type == "KW_WHILE":
            return self.parse_while()
        if tok.type == "KW_READ":
            return self.parse_read()
        if tok.type == "KW_WRITE":
            return self.parse_write()
        if tok.type == "LBRACE":
            return self.parse_block()
        if tok.type == "IDENT":
            return self.parse_assignment()

        self.errors.append(
            CompilerError("Syntax", f"Unexpected token '{tok.value}' at start of statement", tok.line)
        )
        self.synchronize()
        return None

    def parse_var_decl(self) -> Optional[VarDeclNode]:
        type_tok = self.advance()
        var_type = "int" if type_tok.type == "KW_INT" else "float"
        name_tok = self.expect("IDENT", "Expected variable identifier after type")
        if not name_tok:
            self.synchronize()
            return None

        init_expr: Optional[ExprNode] = None
        if self.match("ASSIGN"):
            init_expr = self.parse_expr()

        self.expect("SEMI", "Expected ';' after variable declaration")
        return VarDeclNode(line=type_tok.line, var_type=var_type, name=name_tok.value, init_expr=init_expr)

    def parse_assignment(self) -> Optional[AssignNode]:
        name_tok = self.advance()
        if not self.expect("ASSIGN", "Expected '=' in assignment"):
            self.synchronize()
            return None
        expr = self.parse_expr()
        self.expect("SEMI", "Expected ';' after assignment")
        return AssignNode(line=name_tok.line, name=name_tok.value, expr=expr)

    def parse_read(self) -> Optional[ReadNode]:
        kw_tok = self.advance()
        self.expect("LPAREN", "Expected '(' after 'read'")
        name_tok = self.expect("IDENT", "Expected variable identifier inside 'read(...)'")
        self.expect("RPAREN", "Expected ')' after variable identifier in 'read(...)'")
        self.expect("SEMI", "Expected ';' after 'read(...)'")
        if not name_tok:
            return None
        return ReadNode(line=kw_tok.line, name=name_tok.value)

    def parse_write(self) -> Optional[WriteNode]:
        kw_tok = self.advance()
        self.expect("LPAREN", "Expected '(' after 'write'")
        expr = self.parse_expr()
        self.expect("RPAREN", "Expected ')' after expression in 'write(...)'")
        self.expect("SEMI", "Expected ';' after 'write(...)'")
        return WriteNode(line=kw_tok.line, expr=expr)

    def parse_block(self) -> BlockNode:
        lbrace = self.expect("LBRACE", "Expected '{'")
        line = lbrace.line if lbrace else self.current.line
        stmts: List[ASTNode] = []
        while self.current.type not in ("RBRACE", "EOF"):
            stmt = self.parse_statement()
            if stmt is not None:
                stmts.append(stmt)
        self.expect("RBRACE", "Expected '}' to close block")
        return BlockNode(line=line, statements=stmts)

    def parse_if(self) -> IfNode:
        kw_tok = self.advance()
        self.expect("LPAREN", "Expected '(' after 'if'")
        cond = self.parse_expr()
        self.expect("RPAREN", "Expected ')' after 'if' condition")
        then_block = self.parse_block()
        else_block: Optional[BlockNode] = None
        if self.match("KW_ELSE"):
            else_block = self.parse_block()
        return IfNode(line=kw_tok.line, condition=cond, then_branch=then_block, else_branch=else_block)

    def parse_while(self) -> WhileNode:
        kw_tok = self.advance()
        self.expect("LPAREN", "Expected '(' after 'while'")
        cond = self.parse_expr()
        self.expect("RPAREN", "Expected ')' after 'while' condition")
        body = self.parse_block()
        return WhileNode(line=kw_tok.line, condition=cond, body=body)

    def parse_expr(self) -> ExprNode:
        return self.parse_comparison()

    def parse_comparison(self) -> ExprNode:
        node = self.parse_additive()
        while self.current.type in ("LT", "LE", "GT", "GE", "EQ", "NE"):
            op_tok = self.advance()
            right = self.parse_additive()
            node = BinaryOpNode(line=op_tok.line, op=op_tok.value, left=node, right=right)
        return node

    def parse_additive(self) -> ExprNode:
        node = self.parse_multiplicative()
        while self.current.type in ("PLUS", "MINUS"):
            op_tok = self.advance()
            right = self.parse_multiplicative()
            node = BinaryOpNode(line=op_tok.line, op=op_tok.value, left=node, right=right)
        return node

    def parse_multiplicative(self) -> ExprNode:
        node = self.parse_unary()
        while self.current.type in ("MUL", "DIV"):
            op_tok = self.advance()
            right = self.parse_unary()
            node = BinaryOpNode(line=op_tok.line, op=op_tok.value, left=node, right=right)
        return node

    def parse_unary(self) -> ExprNode:
        if self.current.type in ("PLUS", "MINUS"):
            op_tok = self.advance()
            operand = self.parse_unary()
            return UnaryOpNode(line=op_tok.line, op=op_tok.value, operand=operand)
        return self.parse_primary()

    def parse_primary(self) -> ExprNode:
        tok = self.current
        if tok.type == "INT":
            self.advance()
            return LiteralNode(line=tok.line, value=int(tok.value), lit_type="int")
        if tok.type == "FLOAT":
            self.advance()
            return LiteralNode(line=tok.line, value=float(tok.value), lit_type="float")
        if tok.type == "IDENT":
            self.advance()
            return VarRefNode(line=tok.line, name=tok.value)
        if self.match("LPAREN"):
            expr = self.parse_expr()
            self.expect("RPAREN", "Expected ')' after parenthesized expression")
            return expr

        self.errors.append(
            CompilerError("Syntax", f"Expected expression, got '{tok.value}'", tok.line)
        )
        self.advance()
        err_node = LiteralNode(line=tok.line, value=0, lit_type="int")
        err_node.inferred_type = "int"
        return err_node


def format_ast(node: ASTNode, indent: int = 0) -> List[str]:
    pad = "  " * indent
    if isinstance(node, ProgramNode):
        lines = [f"{pad}Program"]
        for s in node.statements:
            lines.extend(format_ast(s, indent + 1))
        return lines
    if isinstance(node, VarDeclNode):
        lines = [f"{pad}VarDecl({node.var_type} {node.name})"]
        if node.init_expr:
            lines.extend(format_ast(node.init_expr, indent + 1))
        return lines
    if isinstance(node, AssignNode):
        return [f"{pad}Assign({node.name})"] + format_ast(node.expr, indent + 1)
    if isinstance(node, ReadNode):
        return [f"{pad}Read({node.name})"]
    if isinstance(node, WriteNode):
        return [f"{pad}Write"] + format_ast(node.expr, indent + 1)
    if isinstance(node, BlockNode):
        lines = [f"{pad}Block"]
        for s in node.statements:
            lines.extend(format_ast(s, indent + 1))
        return lines
    if isinstance(node, IfNode):
        lines = [f"{pad}If"] + format_ast(node.condition, indent + 1) + [f"{pad}  Then"]
        lines.extend(format_ast(node.then_branch, indent + 2))
        if node.else_branch:
            lines.append(f"{pad}  Else")
            lines.extend(format_ast(node.else_branch, indent + 2))
        return lines
    if isinstance(node, WhileNode):
        return (
            [f"{pad}While"]
            + format_ast(node.condition, indent + 1)
            + [f"{pad}  Body"]
            + format_ast(node.body, indent + 2)
        )
    if isinstance(node, BinaryOpNode):
        return (
            [f"{pad}BinOp({node.op})"]
            + format_ast(node.left, indent + 1)
            + format_ast(node.right, indent + 1)
        )
    if isinstance(node, UnaryOpNode):
        return [f"{pad}UnaryOp({node.op})"] + format_ast(node.operand, indent + 1)
    if isinstance(node, LiteralNode):
        return [f"{pad}Literal({node.value} : {node.lit_type})"]
    if isinstance(node, VarRefNode):
        return [f"{pad}VarRef({node.name})"]
    return [f"{pad}{type(node).__name__}"]


# 3. SEMANTIC ANALYSIS


@dataclass
class SymbolInfo:
    name: str
    var_type: str
    initialized: bool
    decl_line: int


class SemanticAnalyzer:
    def __init__(self):
        self.scopes: List[Dict[str, SymbolInfo]] = [{}]
        self.errors: List[CompilerError] = []
        self.all_symbols: Dict[str, str] = {}

    def enter_scope(self):
        self.scopes.append({})

    def exit_scope(self):
        self.scopes.pop()

    def declare(self, name: str, var_type: str, initialized: bool, line: int) -> Optional[SymbolInfo]:
        current_scope = self.scopes[-1]
        if name in current_scope:
            prev = current_scope[name]
            self.errors.append(
                CompilerError(
                    "Semantic",
                    f"Duplicate declaration of '{name}' (previously declared on line {prev.decl_line})",
                    line,
                )
            )
            return None
        info = SymbolInfo(name=name, var_type=var_type, initialized=initialized, decl_line=line)
        current_scope[name] = info
        self.all_symbols[name] = var_type
        return info

    def lookup(self, name: str) -> Optional[SymbolInfo]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def analyze(self, program: ProgramNode) -> Dict[str, str]:
        for stmt in program.statements:
            self.visit_stmt(stmt)
        return self.all_symbols

    def visit_stmt(self, node: ASTNode):
        if isinstance(node, VarDeclNode):
            init_ok = False
            if node.init_expr is not None:
                expr_type = self.visit_expr(node.init_expr)
                if node.var_type == "int" and expr_type == "float":
                    self.errors.append(
                        CompilerError(
                            "Semantic",
                            f"Type mismatch: cannot assign 'float' to 'int' variable '{node.name}'",
                            node.line,
                        )
                    )
                init_ok = True
            info = self.declare(node.name, node.var_type, initialized=init_ok, line=node.line)
            if info and node.init_expr is not None:
                info.initialized = True

        elif isinstance(node, AssignNode):
            sym = self.lookup(node.name)
            expr_type = self.visit_expr(node.expr)
            if sym is None:
                self.errors.append(
                    CompilerError("Semantic", f"Undeclared variable '{node.name}' in assignment", node.line)
                )
            else:
                if sym.var_type == "int" and expr_type == "float":
                    self.errors.append(
                        CompilerError(
                            "Semantic",
                            f"Invalid assignment: cannot assign 'float' to 'int' variable '{node.name}'",
                            node.line,
                        )
                    )
                sym.initialized = True

        elif isinstance(node, ReadNode):
            sym = self.lookup(node.name)
            if sym is None:
                self.errors.append(
                    CompilerError("Semantic", f"Undeclared variable '{node.name}' in read()", node.line)
                )
            else:
                sym.initialized = True

        elif isinstance(node, WriteNode):
            self.visit_expr(node.expr)

        elif isinstance(node, BlockNode):
            self.enter_scope()
            for s in node.statements:
                self.visit_stmt(s)
            self.exit_scope()

        elif isinstance(node, IfNode):
            self.visit_expr(node.condition)
            self.visit_stmt(node.then_branch)
            if node.else_branch is not None:
                self.visit_stmt(node.else_branch)

        elif isinstance(node, WhileNode):
            self.visit_expr(node.condition)
            self.visit_stmt(node.body)

    def visit_expr(self, expr: ExprNode) -> str:
        if isinstance(expr, LiteralNode):
            expr.inferred_type = expr.lit_type
            return expr.lit_type

        if isinstance(expr, VarRefNode):
            sym = self.lookup(expr.name)
            if sym is None:
                self.errors.append(
                    CompilerError("Semantic", f"Undeclared variable '{expr.name}'", expr.line)
                )
                expr.inferred_type = "int"
                return "int"
            if not sym.initialized:
                self.errors.append(
                    CompilerError("Semantic", f"Variable '{expr.name}' used before initialization", expr.line)
                )
            expr.inferred_type = sym.var_type
            return sym.var_type

        if isinstance(expr, UnaryOpNode):
            op_type = self.visit_expr(expr.operand)
            expr.inferred_type = op_type
            return op_type

        if isinstance(expr, BinaryOpNode):
            left_t = self.visit_expr(expr.left)
            right_t = self.visit_expr(expr.right)
            if expr.op in ("<", "<=", ">", ">=", "==", "!="):
                expr.inferred_type = "int"
                return "int"
            result_t = "float" if ("float" in (left_t, right_t)) else "int"
            expr.inferred_type = result_t
            return result_t

        expr.inferred_type = "int"
        return "int"


# 4. INTERMEDIATE CODE GENERATION (THREE-ADDRESS CODE / TAC)


@dataclass
class TACInstr:
    op: str
    arg1: Optional[str] = None
    arg2: Optional[str] = None
    result: Optional[str] = None
    var_type: Optional[str] = None
    binop: Optional[str] = None

    def format(self) -> str:
        if self.op == "LABEL":
            return f"{self.result}:"
        if self.op == "GOTO":
            return f"goto {self.result}"
        if self.op == "IF_FALSE":
            return f"ifFalse {self.arg1} goto {self.result}"
        if self.op == "COPY":
            return f"{self.result} = {self.arg1}"
        if self.op == "UNARY":
            return f"{self.result} = {self.arg1}{self.arg2}"
        if self.op == "BINOP":
            return f"{self.result} = {self.arg1} {self.binop} {self.arg2}"
        if self.op == "CAST_FLOAT":
            return f"{self.result} = (float) {self.arg1}"
        if self.op == "READ":
            return f"read {self.result}"
        if self.op == "WRITE":
            return f"write {self.arg1}"
        return f"{self.op} {self.arg1 or ''} {self.arg2 or ''} -> {self.result or ''}".strip()


class TACGenerator:
    def __init__(self, symbol_types: Dict[str, str]):
        self.symbol_types = symbol_types
        self.temp_count = 0
        self.label_count = 0
        self.instructions: List[TACInstr] = []

    def new_temp(self, var_type: str = "int") -> str:
        self.temp_count += 1
        return f"t{self.temp_count}"

    def new_label(self) -> str:
        self.label_count += 1
        return f"L{self.label_count}"

    def generate(self, program: ProgramNode) -> List[TACInstr]:
        for stmt in program.statements:
            self.gen_stmt(stmt)
        return self.instructions

    def gen_stmt(self, node: ASTNode):
        if isinstance(node, VarDeclNode):
            if node.init_expr is not None:
                val = self.gen_expr(node.init_expr)
                if node.var_type == "float" and node.init_expr.inferred_type == "int":
                    cast_t = self.new_temp("float")
                    self.instructions.append(
                        TACInstr(op="CAST_FLOAT", arg1=val, result=cast_t, var_type="float")
                    )
                    val = cast_t
                self.instructions.append(
                    TACInstr(op="COPY", arg1=val, result=node.name, var_type=node.var_type)
                )

        elif isinstance(node, AssignNode):
            val = self.gen_expr(node.expr)
            target_type = self.symbol_types.get(node.name, node.expr.inferred_type or "int")
            if target_type == "float" and node.expr.inferred_type == "int":
                cast_t = self.new_temp("float")
                self.instructions.append(
                    TACInstr(op="CAST_FLOAT", arg1=val, result=cast_t, var_type="float")
                )
                val = cast_t
            self.instructions.append(
                TACInstr(op="COPY", arg1=val, result=node.name, var_type=target_type)
            )

        elif isinstance(node, ReadNode):
            vtype = self.symbol_types.get(node.name, "int")
            self.instructions.append(TACInstr(op="READ", result=node.name, var_type=vtype))

        elif isinstance(node, WriteNode):
            val = self.gen_expr(node.expr)
            self.instructions.append(
                TACInstr(op="WRITE", arg1=val, var_type=node.expr.inferred_type or "int")
            )

        elif isinstance(node, BlockNode):
            for s in node.statements:
                self.gen_stmt(s)

        elif isinstance(node, IfNode):
            cond_temp = self.gen_expr(node.condition)
            else_label = self.new_label()
            end_label = self.new_label()

            self.instructions.append(TACInstr(op="IF_FALSE", arg1=cond_temp, result=else_label))
            self.gen_stmt(node.then_branch)
            self.instructions.append(TACInstr(op="GOTO", result=end_label))
            self.instructions.append(TACInstr(op="LABEL", result=else_label))
            if node.else_branch is not None:
                self.gen_stmt(node.else_branch)
            self.instructions.append(TACInstr(op="LABEL", result=end_label))

        elif isinstance(node, WhileNode):
            start_label = self.new_label()
            end_label = self.new_label()

            self.instructions.append(TACInstr(op="LABEL", result=start_label))
            cond_temp = self.gen_expr(node.condition)
            self.instructions.append(TACInstr(op="IF_FALSE", arg1=cond_temp, result=end_label))
            self.gen_stmt(node.body)
            self.instructions.append(TACInstr(op="GOTO", result=start_label))
            self.instructions.append(TACInstr(op="LABEL", result=end_label))

    def gen_expr(self, expr: ExprNode) -> str:
        if isinstance(expr, LiteralNode):
            return str(expr.value)

        if isinstance(expr, VarRefNode):
            return expr.name

        if isinstance(expr, UnaryOpNode):
            operand = self.gen_expr(expr.operand)
            if expr.op == "+":
                return operand
            temp = self.new_temp(expr.inferred_type or "int")
            self.instructions.append(
                TACInstr(
                    op="UNARY",
                    arg1="-",
                    arg2=operand,
                    result=temp,
                    var_type=expr.inferred_type or "int",
                )
            )
            return temp

        if isinstance(expr, BinaryOpNode):
            left = self.gen_expr(expr.left)
            right = self.gen_expr(expr.right)
            temp = self.new_temp(expr.inferred_type or "int")
            self.instructions.append(
                TACInstr(
                    op="BINOP",
                    arg1=left,
                    arg2=right,
                    result=temp,
                    var_type=expr.inferred_type or "int",
                    binop=expr.op,
                )
            )
            return temp

        return "0"


# 5. CODE OPTIMIZATION


def _parse_number(s: Optional[str]) -> Optional[Tuple[str, Any]]:
    if s is None:
        return None
    try:
        if "." in s:
            return ("float", float(s))
        return ("int", int(s))
    except ValueError:
        return None


def _eval_binop(op: str, a: Any, b: Any) -> Any:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            return None
        if isinstance(a, float) or isinstance(b, float):
            return a / b
        return a // b
    if op == "<":
        return 1 if a < b else 0
    if op == "<=":
        return 1 if a <= b else 0
    if op == ">":
        return 1 if a > b else 0
    if op == ">=":
        return 1 if a >= b else 0
    if op == "==":
        return 1 if a == b else 0
    if op == "!=":
        return 1 if a != b else 0
    return None


def optimize_tac(instructions: List[TACInstr]) -> Tuple[List[TACInstr], List[str]]:
    notes: List[str] = []
    pass1: List[TACInstr] = []

    # Pass 1: Constant folding & algebraic identities
    for instr in instructions:
        if instr.op == "BINOP" and instr.binop and instr.result:
            left, op, right = instr.arg1 or "0", instr.binop, instr.arg2 or "0"
            l_num = _parse_number(left)
            r_num = _parse_number(right)

            if l_num and r_num:
                folded = _eval_binop(op, l_num[1], r_num[1])
                if folded is not None:
                    folded_str = str(folded)
                    pass1.append(
                        TACInstr(op="COPY", arg1=folded_str, result=instr.result, var_type=instr.var_type)
                    )
                    notes.append(f"Constant folding: {left} {op} {right} -> {folded_str}")
                    continue

            if op == "+" and right == "0":
                pass1.append(TACInstr(op="COPY", arg1=left, result=instr.result, var_type=instr.var_type))
                notes.append(f"Algebraic simplification: {left} + 0 -> {left}")
                continue
            if op == "+" and left == "0":
                pass1.append(TACInstr(op="COPY", arg1=right, result=instr.result, var_type=instr.var_type))
                notes.append(f"Algebraic simplification: 0 + {right} -> {right}")
                continue
            if op == "-" and right == "0":
                pass1.append(TACInstr(op="COPY", arg1=left, result=instr.result, var_type=instr.var_type))
                notes.append(f"Algebraic simplification: {left} - 0 -> {left}")
                continue
            if op == "*" and right == "1":
                pass1.append(TACInstr(op="COPY", arg1=left, result=instr.result, var_type=instr.var_type))
                notes.append(f"Algebraic simplification: {left} * 1 -> {left}")
                continue
            if op == "*" and left == "1":
                pass1.append(TACInstr(op="COPY", arg1=right, result=instr.result, var_type=instr.var_type))
                notes.append(f"Algebraic simplification: 1 * {right} -> {right}")
                continue

        pass1.append(instr)

    # Pass 2: Copy propagation within straight-line blocks (reset at labels/jumps)
    copy_map: Dict[str, str] = {}
    pass2: List[TACInstr] = []

    def resolve(name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        seen = set()
        cur = name
        while cur in copy_map and cur not in seen:
            seen.add(cur)
            cur = copy_map[cur]
        return cur

    for instr in pass1:
        if instr.op in ("LABEL", "GOTO", "IF_FALSE"):
            copy_map.clear()
            if instr.op == "IF_FALSE":
                new_arg1 = resolve(instr.arg1)
                if new_arg1 != instr.arg1:
                    notes.append(f"Copy propagation: {instr.arg1} -> {new_arg1}")
                pass2.append(TACInstr(op="IF_FALSE", arg1=new_arg1, result=instr.result))
            else:
                pass2.append(instr)
            continue

        if instr.op == "BINOP":
            new_a1 = resolve(instr.arg1)
            new_a2 = resolve(instr.arg2)
            if new_a1 != instr.arg1 or new_a2 != instr.arg2:
                notes.append(f"Copy propagation in {instr.result}")
            pass2.append(
                TACInstr(
                    op="BINOP",
                    arg1=new_a1,
                    arg2=new_a2,
                    result=instr.result,
                    var_type=instr.var_type,
                    binop=instr.binop,
                )
            )
            if instr.result:
                copy_map.pop(instr.result, None)

        elif instr.op == "UNARY":
            new_a2 = resolve(instr.arg2)
            if new_a2 != instr.arg2:
                notes.append(f"Copy propagation in {instr.result}")
            pass2.append(
                TACInstr(
                    op="UNARY",
                    arg1=instr.arg1,
                    arg2=new_a2,
                    result=instr.result,
                    var_type=instr.var_type,
                )
            )
            if instr.result:
                copy_map.pop(instr.result, None)

        elif instr.op == "CAST_FLOAT":
            new_a1 = resolve(instr.arg1)
            pass2.append(
                TACInstr(op="CAST_FLOAT", arg1=new_a1, result=instr.result, var_type=instr.var_type)
            )
            if instr.result:
                copy_map.pop(instr.result, None)

        elif instr.op == "COPY" and instr.result:
            new_a1 = resolve(instr.arg1)
            if new_a1 != instr.arg1:
                notes.append(f"Copy propagation: {instr.result} = {instr.arg1} -> {new_a1}")
            pass2.append(
                TACInstr(op="COPY", arg1=new_a1, result=instr.result, var_type=instr.var_type)
            )
            keys_to_drop = [k for k, v in copy_map.items() if k == instr.result or v == instr.result]
            for k in keys_to_drop:
                copy_map.pop(k, None)
            if new_a1 and new_a1 != instr.result:
                copy_map[instr.result] = new_a1

        elif instr.op == "WRITE":
            new_a1 = resolve(instr.arg1)
            if new_a1 != instr.arg1:
                notes.append(f"Copy propagation in write: {instr.arg1} -> {new_a1}")
            pass2.append(TACInstr(op="WRITE", arg1=new_a1, var_type=instr.var_type))

        elif instr.op == "READ" and instr.result:
            copy_map.pop(instr.result, None)
            pass2.append(instr)

        else:
            pass2.append(instr)

    # Pass 3: Dead temporary elimination (remove unused tN definitions)
    used_names = set()
    for instr in pass2:
        if instr.op in ("COPY", "UNARY", "CAST_FLOAT", "WRITE", "IF_FALSE") and instr.arg1:
            used_names.add(instr.arg1)
        if instr.op == "UNARY" and instr.arg2:
            used_names.add(instr.arg2)
        if instr.op == "BINOP":
            if instr.arg1:
                used_names.add(instr.arg1)
            if instr.arg2:
                used_names.add(instr.arg2)

    pass3: List[TACInstr] = []
    for instr in pass2:
        is_temp_def = (
            instr.result is not None
            and re.fullmatch(r"t\d+", instr.result) is not None
            and instr.op in ("COPY", "BINOP", "UNARY", "CAST_FLOAT")
        )
        if is_temp_def and instr.result not in used_names:
            notes.append(f"Dead temporary eliminated: '{instr.result}'")
            continue
        pass3.append(instr)

    return pass3, notes


# 6. TARGET CODE GENERATION (x86-64 NASM ASSEMBLY) & EXECUTION


def _float_to_hex_qword(val: float) -> str:
    packed = struct.pack("<d", float(val))
    as_int = int.from_bytes(packed, "little")
    return f"0x{as_int:016x}"


def generate_nasm_x86_64(instructions: List[TACInstr], symbol_types: Dict[str, str]) -> str:
    temps = set()
    for instr in instructions:
        for candidate in (instr.arg1, instr.arg2, instr.result):
            if candidate and re.fullmatch(r"t\d+", candidate):
                temps.add(candidate)

    all_slots = sorted(set(symbol_types.keys()) | temps)

    lines: List[str] = [
        "global main",
        "extern printf",
        "extern scanf",
        "",
        "section .data",
        '  fmt_int_in:    db "%lld", 0',
        '  fmt_int_out:   db "%lld", 10, 0',
        '  fmt_float_in:  db "%lf", 0',
        '  fmt_float_out: db "%g", 10, 0',
        "",
        "section .bss",
    ]
    for name in all_slots:
        lines.append(f"  {name}: resq 1")

    lines.extend([
        "",
        "section .text",
        "main:",
        "  push rbp",
        "  mov rbp, rsp",
        "  sub rsp, 48",
    ])

    for instr in instructions:
        if instr.op == "LABEL":
            lines.append(f"{instr.result}:")
        elif instr.op == "GOTO":
            lines.append(f"  jmp {instr.result}")
        elif instr.op == "IF_FALSE":
            num = _parse_number(instr.arg1)
            if num is not None:
                lines.append(f"  mov rax, {int(num[1])}")
            else:
                lines.append(f"  mov rax, [rel {instr.arg1}]")
            lines.append("  cmp rax, 0")
            lines.append(f"  je {instr.result}")
        elif instr.op == "READ" and instr.result:
            is_flt = (instr.var_type == "float" or symbol_types.get(instr.result) == "float")
            fmt_label = "fmt_float_in" if is_flt else "fmt_int_in"
            lines.extend([
                f"  lea rcx, [rel {fmt_label}]",
                f"  lea rdx, [rel {instr.result}]",
                "  call scanf",
            ])
        elif instr.op == "WRITE":
            num = _parse_number(instr.arg1)
            is_flt = (instr.var_type == "float") or (num is not None and num[0] == "float")
            if is_flt:
                if num is not None:
                    lines.append(f"  mov rax, {_float_to_hex_qword(float(num[1]))}")
                    lines.append("  movq xmm1, rax")
                else:
                    lines.append(f"  movsd xmm1, [rel {instr.arg1}]")
                lines.extend([
                    "  movq rdx, xmm1",
                    "  lea rcx, [rel fmt_float_out]",
                    "  call printf",
                ])
            else:
                if num is not None:
                    lines.append(f"  mov rdx, {int(num[1])}")
                else:
                    lines.append(f"  mov rdx, [rel {instr.arg1}]")
                lines.extend([
                    "  lea rcx, [rel fmt_int_out]",
                    "  call printf",
                ])
        elif instr.op == "CAST_FLOAT" and instr.result:
            num = _parse_number(instr.arg1)
            if num is not None:
                lines.append(f"  mov rax, {int(num[1])}")
                lines.append("  cvtsi2sd xmm0, rax")
            else:
                lines.append(f"  cvtsi2sd xmm0, qword [rel {instr.arg1}]")
            lines.append(f"  movsd [rel {instr.result}], xmm0")
        elif instr.op == "COPY" and instr.result:
            num = _parse_number(instr.arg1)
            if num is not None:
                if num[0] == "float":
                    lines.append(f"  mov rax, {_float_to_hex_qword(float(num[1]))}")
                else:
                    lines.append(f"  mov rax, {int(num[1])}")
                lines.append(f"  mov [rel {instr.result}], rax")
            else:
                lines.append(f"  mov rax, [rel {instr.arg1}]")
                lines.append(f"  mov [rel {instr.result}], rax")
        elif instr.op == "UNARY" and instr.result:
            num = _parse_number(instr.arg2)
            if instr.var_type == "float":
                if num is not None:
                    lines.append(f"  mov rax, {_float_to_hex_qword(-float(num[1]))}")
                    lines.append(f"  mov [rel {instr.result}], rax")
                else:
                    lines.append(f"  movsd xmm0, [rel {instr.arg2}]")
                    lines.append("  xorpd xmm1, xmm1")
                    lines.append("  subsd xmm1, xmm0")
                    lines.append(f"  movsd [rel {instr.result}], xmm1")
            else:
                if num is not None:
                    lines.append(f"  mov rax, {-int(num[1])}")
                else:
                    lines.append(f"  mov rax, [rel {instr.arg2}]")
                    lines.append("  neg rax")
                lines.append(f"  mov [rel {instr.result}], rax")
        elif instr.op == "BINOP" and instr.binop and instr.result:
            op = instr.binop
            left = instr.arg1 or "0"
            right = instr.arg2 or "0"
            l_num = _parse_number(left)
            r_num = _parse_number(right)
            is_flt = (
                instr.var_type == "float"
                or (l_num is not None and l_num[0] == "float")
                or (r_num is not None and r_num[0] == "float")
            )

            if is_flt:
                if l_num is not None:
                    lines.append(f"  mov rax, {_float_to_hex_qword(float(l_num[1]))}")
                    lines.append("  movq xmm0, rax")
                else:
                    lines.append(f"  movsd xmm0, [rel {left}]")

                if r_num is not None:
                    lines.append(f"  mov rax, {_float_to_hex_qword(float(r_num[1]))}")
                    lines.append("  movq xmm1, rax")
                else:
                    lines.append(f"  movsd xmm1, [rel {right}]")

                if op == "+":
                    lines.append("  addsd xmm0, xmm1")
                    lines.append(f"  movsd [rel {instr.result}], xmm0")
                elif op == "-":
                    lines.append("  subsd xmm0, xmm1")
                    lines.append(f"  movsd [rel {instr.result}], xmm0")
                elif op == "*":
                    lines.append("  mulsd xmm0, xmm1")
                    lines.append(f"  movsd [rel {instr.result}], xmm0")
                elif op == "/":
                    lines.append("  divsd xmm0, xmm1")
                    lines.append(f"  movsd [rel {instr.result}], xmm0")
                elif op in ("<", "<=", ">", ">=", "==", "!="):
                    cmp_inst = {
                        "<": "cmpltpd xmm0, xmm1",
                        "<=": "cmplepd xmm0, xmm1",
                        ">": "cmpnlepd xmm0, xmm1",
                        ">=": "cmpnltpd xmm0, xmm1",
                        "==": "cmpeqpd xmm0, xmm1",
                        "!=": "cmpneqpd xmm0, xmm1",
                    }[op]
                    lines.append(f"  {cmp_inst}")
                    lines.append("  movq rax, xmm0")
                    lines.append("  and rax, 1")
                    lines.append(f"  mov [rel {instr.result}], rax")
            else:
                if l_num is not None:
                    lines.append(f"  mov rax, {int(l_num[1])}")
                else:
                    lines.append(f"  mov rax, [rel {left}]")
                lines.append("  push rax")

                if r_num is not None:
                    lines.append(f"  mov rax, {int(r_num[1])}")
                else:
                    lines.append(f"  mov rax, [rel {right}]")
                lines.append("  mov rbx, rax")
                lines.append("  pop rax")

                if op == "+":
                    lines.append("  add rax, rbx")
                elif op == "-":
                    lines.append("  sub rax, rbx")
                elif op == "*":
                    lines.append("  imul rax, rbx")
                elif op == "/":
                    lines.append("  cqo")
                    lines.append("  idiv rbx")
                elif op in ("<", "<=", ">", ">=", "==", "!="):
                    set_inst = {
                        "<": "setl al",
                        "<=": "setle al",
                        ">": "setg al",
                        ">=": "setge al",
                        "==": "sete al",
                        "!=": "setne al",
                    }[op]
                    lines.extend([
                        "  cmp rax, rbx",
                        "  mov rax, 0",
                        f"  {set_inst}",
                        "  movzx rax, al",
                    ])
                lines.append(f"  mov [rel {instr.result}], rax")

    lines.extend([
        "  mov rax, 0",
        "  add rsp, 48",
        "  pop rbp",
        "  ret",
    ])
    return "\n".join(lines)


def try_assemble_nasm(asm_code: str, stdin_data: Optional[str] = None) -> str:
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_path = f"{tmpdir}/prog.asm"
            obj_path = f"{tmpdir}/prog.o"
            exe_path = f"{tmpdir}/prog.exe"
            with open(asm_path, "w", encoding="utf-8") as f:
                f.write(asm_code)
            subprocess.run(["nasm", "-f", "win64", asm_path, "-o", obj_path], check=True, capture_output=True)
            subprocess.run(["gcc", obj_path, "-o", exe_path], check=True, capture_output=True)
            run_res = subprocess.run(
                [exe_path],
                input=stdin_data,
                check=True,
                capture_output=True,
                text=True,
            )
            return f"NASM (win64) assembled & ran natively. Output: {run_res.stdout.strip().splitlines()}"
    except FileNotFoundError:
        return "NASM/GCC not found in PATH; NASM code generated and program executed via TAC engine."
    except subprocess.CalledProcessError as e:
        stderr_out = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or str(e))
        return f"NASM/GCC failed: {stderr_out.strip()}"


def run_tac_interpreter(instructions: List[TACInstr], inputs: Optional[List[str]] = None) -> List[str]:
    mem: Dict[str, Any] = {}
    labels: Dict[str, int] = {}
    for idx, instr in enumerate(instructions):
        if instr.op == "LABEL" and instr.result:
            labels[instr.result] = idx

    input_iter = iter(inputs or [])
    outputs: List[str] = []
    pc = 0

    def val_of(operand: Optional[str]) -> Any:
        if operand is None:
            return 0
        num = _parse_number(operand)
        if num is not None:
            return num[1]
        return mem.get(operand, 0)

    while pc < len(instructions):
        instr = instructions[pc]

        if instr.op == "LABEL":
            pc += 1
        elif instr.op == "GOTO" and instr.result:
            pc = labels[instr.result]
        elif instr.op == "IF_FALSE" and instr.result:
            if not val_of(instr.arg1):
                pc = labels[instr.result]
            else:
                pc += 1
        elif instr.op == "READ" and instr.result:
            try:
                raw = next(input_iter)
            except StopIteration:
                raw = input(f"read({instr.result}): ")
            if instr.var_type == "float" or "." in raw.strip():
                mem[instr.result] = float(raw.strip())
            else:
                mem[instr.result] = int(raw.strip())
            pc += 1
        elif instr.op == "WRITE":
            v = val_of(instr.arg1)
            outputs.append(str(v))
            pc += 1
        elif instr.op == "CAST_FLOAT" and instr.result:
            mem[instr.result] = float(val_of(instr.arg1))
            pc += 1
        elif instr.op == "COPY" and instr.result:
            v = val_of(instr.arg1)
            if instr.var_type == "float":
                mem[instr.result] = float(v)
            elif instr.var_type == "int" and isinstance(v, float):
                mem[instr.result] = int(v)
            else:
                mem[instr.result] = v
            pc += 1
        elif instr.op == "UNARY" and instr.result:
            v = val_of(instr.arg2)
            mem[instr.result] = -v if instr.arg1 == "-" else v
            pc += 1
        elif instr.op == "BINOP" and instr.binop and instr.result:
            mem[instr.result] = _eval_binop(instr.binop, val_of(instr.arg1), val_of(instr.arg2))
            pc += 1
        else:
            pc += 1

    return outputs


def try_assemble_nasm(asm_code: str, stdin_data: Optional[str] = None) -> str:
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            asm_path = f"{tmpdir}/prog.asm"
            obj_path = f"{tmpdir}/prog.o"
            exe_path = f"{tmpdir}/prog"
            with open(asm_path, "w", encoding="utf-8") as f:
                f.write(asm_code)
            subprocess.run(["nasm", "-f", "elf64", asm_path, "-o", obj_path], check=True, capture_output=True)
            subprocess.run(["gcc", obj_path, "-o", exe_path, "-no-pie"], check=True, capture_output=True)
            run_res = subprocess.run(
                [exe_path],
                input=stdin_data,
                check=True,
                capture_output=True,
                text=True,
            )
            return f"NASM assembled & ran natively. Output: {run_res.stdout.strip().splitlines()}"
    except FileNotFoundError:
        return "NASM/GCC not installed; NASM code generated and program executed via TAC engine."
    except subprocess.CalledProcessError as e:
        return f"NASM/GCC failed: {e}"



# 7. DRIVER & REQUIRED TEST SCENARIOS

def compile_minilang(title: str, source: str, inputs: Optional[List[str]] = None):
    print("=" * 78)
    print(f"TEST: {title}")
    print("=" * 78)
    print("--- Source Code ---")
    print(source.strip())

    # (a) Lexical analysis
    tokens, lex_errors = tokenize(source)
    print("\n--- (a) Lexical Analysis: Token List ---")
    for t in tokens:
        if t.type != "EOF":
            print(f"  {t.type:10s} | {t.value:12s} | line {t.line}")
    for err in lex_errors:
        print(f"  {err}")

    # (b) Syntax analysis
    parser = Parser(tokens)
    ast = parser.parse()
    print("\n--- (b) Syntax Analysis: AST ---")
    for line in format_ast(ast):
        print(f"  {line}")
    for err in parser.errors:
        print(f"  {err}")

    # (c) Semantic analysis
    sem = SemanticAnalyzer()
    symbol_types = sem.analyze(ast)
    print("\n--- (c) Semantic Analysis: Symbol Table ---")
    for name, vtype in symbol_types.items():
        print(f"  {name}: {vtype}")
    for err in sem.errors:
        print(f"  {err}")

    if lex_errors or parser.errors or sem.errors:
        print("\n--- Compilation Aborted Due to Errors Above ---")
        print()
        return

    # (d) Intermediate code generation (TAC)
    tac_gen = TACGenerator(symbol_types)
    raw_tac = tac_gen.generate(ast)
    print("\n--- (d) Intermediate Code (Original TAC) ---")
    for idx, instr in enumerate(raw_tac, 1):
        print(f"  {idx:02d}: {instr.format()}")

    # (e) Code optimization
    opt_tac, opt_notes = optimize_tac(raw_tac)
    print("\n--- (e) Code Optimization (Optimized TAC) ---")
    for note in opt_notes:
        print(f"  * {note}")
    for idx, instr in enumerate(opt_tac, 1):
        print(f"  {idx:02d}: {instr.format()}")

    # (f) Target code generation
    asm_code = generate_nasm_x86_64(opt_tac, symbol_types)
    print("\n--- (f) Target Code (NASM x86-64 Assembly) ---")
    print(asm_code)

    # Execution & output verification
    stdin_str = "\n".join(inputs) + "\n" if inputs else None
    outputs = run_tac_interpreter(opt_tac, inputs=inputs)
    nasm_status = try_assemble_nasm(asm_code, stdin_data=stdin_str)
    print("\n--- Execution Output ---")
    print("  Program Output:", outputs)
    print("  NASM Status:   ", nasm_status)
    print()


if __name__ == "__main__":
    # 1. Declarations, initialization, assignment, arithmetic, I/O, if-else, while loop
    full_program = """
    int x = 10;
    int y;
    float price = 4.5;
    float total_cost;

    y = x * 2 + 0;
    total_cost = price * 3.0;

    if (y > 15) {
        write(100);
    } else {
        write(200);
    }

    int count = 1;
    int sum = 0;
    while (count <= 4) {
        sum = sum + count;
        count = count + 1;
    }
    write(sum);
    write(total_cost);
    """

    # 2. Read + Write + If-Else + While loop
    io_and_loop = """
    int n;
    read(n);
    int i = 1;
    int acc = 0;
    while (i <= n) {
        acc = acc + i;
        i = i + 1;
    }
    if (acc >= 10) {
        write(acc);
    } else {
        write(0);
    }
    """

    # 3. Lexical and Semantic error detection
    error_program = """
    int a = 5;
    float f = 2.5;
    int bad = f;
    undeclared_var = a + 1;
    @
    """

    # 4. Syntax error detection (missing semicolon)
    syntax_error_program = """
    int z = 10
    write(z);
    """

    compile_minilang("Declarations, Arithmetic, If-Else, While & Float", full_program)
    compile_minilang("Read/Write with If-Else & While Loop (n = 5)", io_and_loop, inputs=["5"])
    compile_minilang("Error Detection (Lexical & Semantic Errors)", error_program)
    compile_minilang("Error Detection (Syntax Error)", syntax_error_program)