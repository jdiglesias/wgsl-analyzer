use std::collections::VecDeque;

use hir_def::{
    database::{DefinitionWithBodyId, GlobalConstantId, Lookup as _},
    expression::{
        ArithmeticOperation, BinaryOperation, ComparisonOperation, Expression, ExpressionId,
        LogicOperation, UnaryOperator,
    },
    resolver::Resolver,
};
use triomphe::Arc;
use wgsl_types::{
    inst::{Instance, LiteralInstance},
    syntax::Enumerant,
};

use crate::{
    database::HirDatabase,
    infer::{
        Lowered, TypeContainer, TypeLoweringContext, TypeLoweringError, TypeLoweringErrorKind,
    },
    ty::{Type, TypeKind},
};

/// Result of evaluating a global constant's initializer expression.
/// `None` represents an evaluation failure (e.g. unsupported expression, missing initializer).
///
/// Stores `LiteralInstance` rather than `Instance` because `Instance` contains
/// `Rc` (via `RefInstance`) and is not `Send + Sync`, which salsa requires.
/// Custom `PartialEq` uses `total_cmp` for float variants so `Eq` is sound.
#[derive(Clone, Debug)]
pub struct EvalResult(pub Option<LiteralInstance>);

impl PartialEq for EvalResult {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => literal_total_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl Eq for EvalResult {}

fn literal_total_eq(a: &LiteralInstance, b: &LiteralInstance) -> bool {
    use std::cmp::Ordering;
    match (a, b) {
        (LiteralInstance::Bool(a), LiteralInstance::Bool(b)) => a == b,
        (LiteralInstance::AbstractInt(a), LiteralInstance::AbstractInt(b)) => a == b,
        (LiteralInstance::I32(a), LiteralInstance::I32(b)) => a == b,
        (LiteralInstance::U32(a), LiteralInstance::U32(b)) => a == b,
        (LiteralInstance::F32(a), LiteralInstance::F32(b)) => a.total_cmp(b) == Ordering::Equal,
        (LiteralInstance::F16(a), LiteralInstance::F16(b)) => a.total_cmp(b) == Ordering::Equal,
        (LiteralInstance::AbstractFloat(a), LiteralInstance::AbstractFloat(b)) => {
            a.total_cmp(b) == Ordering::Equal
        },
        _ => false,
    }
}

/// Salsa query: evaluate a global constant's initializer to a concrete value.
pub fn eval_query(
    database: &dyn HirDatabase,
    id: GlobalConstantId,
) -> Arc<EvalResult> {
    let body = database.body(DefinitionWithBodyId::GlobalConstant(id));
    let root_expr = match body.root.as_ref().and_then(|r| r.as_ref().right()) {
        Some(expr) => *expr,
        None => return Arc::new(EvalResult(None)),
    };

    let file_id = id.lookup(database).file_id;
    let module_info = database.item_tree(file_id);
    let resolver = Resolver::default().push_module_scope(file_id, module_info);

    let mut ctx = TypeLoweringContext::new(database, &resolver, &body.store);
    let literal = ctx.eval_expression(root_expr).and_then(|instance| match instance {
        Instance::Literal(lit) => Some(lit),
        _ => None,
    });
    Arc::new(EvalResult(literal))
}

#[expect(clippy::trivially_copy_pass_by_ref, reason = "must match salsa")]
pub fn eval_cycle_result(
    _database: &dyn HirDatabase,
    _cycle: &[String],
    _id: &GlobalConstantId,
) -> Arc<EvalResult> {
    Arc::new(EvalResult(None))
}

impl TypeLoweringContext<'_> {
    /// Used for template checking.
    /// There, many expressions are guaranteed to evaluate to a type, or a scalar.
    /// For example, `array<f32, 3 + 5>`.
    /// `None` is returned for the "error" instance.
    fn eval_expression(
        &mut self,
        expression: ExpressionId,
    ) -> Option<Instance> {
        let instance: Instance = match &self.store[expression] {
            Expression::Missing => {
                return None; // missing expression are a parser error
            },
            Expression::BinaryOperation {
                left_side,
                right_side,
                operation,
            } => self.eval_binary_op(*left_side, *right_side, *operation)?,
            Expression::UnaryOperator {
                expression,
                operator,
            } => self.eval_unary_op(*expression, *operator)?,
            Expression::IdentExpression(ident_expression) => {
                let resolved = self.lower(
                    TypeContainer::Expression(expression),
                    &ident_expression.path,
                    &ident_expression.template_parameters,
                );
                if let Lowered::GlobalConstant(id) = resolved {
                    return self.database.eval(id).0.map(Instance::Literal);
                }
                return None;
            },
            #[expect(
                clippy::match_same_arms,
                reason = "TODO: const evaluation not implemented, see https://github.com/wgsl-analyzer/wgsl-analyzer/issues/670"
            )]
            Expression::Field { .. }
            | Expression::Index { .. }
            | Expression::Call { .. } => {
                return None;
            },
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                clippy::as_conversions,
                reason = "TODO: make invalid state unrepresentable; see: https://github.com/wgsl-analyzer/wgsl-analyzer/issues/675"
            )]
            Expression::Literal(literal) => {
                use hir_def::expression::{BuiltinFloat, BuiltinInt, Literal};
                match literal {
                    Literal::Int(value, BuiltinInt::I32) => {
                        Instance::Literal(LiteralInstance::I32(*value as i32))
                    },
                    Literal::Int(value, BuiltinInt::U32) => {
                        Instance::Literal(LiteralInstance::U32(*value as u32))
                    },
                    Literal::Int(value, BuiltinInt::Abstract) => {
                        Instance::Literal(LiteralInstance::AbstractInt(*value as i64))
                    },
                    Literal::Float(bits, BuiltinFloat::F32) => {
                        Instance::Literal(LiteralInstance::F32(f64::from_bits(*bits) as f32))
                    },
                    Literal::Float(bits, BuiltinFloat::Abstract) => {
                        Instance::Literal(LiteralInstance::AbstractFloat(f64::from_bits(*bits)))
                    },
                    Literal::Float(bits, BuiltinFloat::F16) => {
                        let abstract_float =
                            Instance::Literal(LiteralInstance::AbstractFloat(f64::from_bits(*bits)));
                        return wgsl_types::builtin::ctor::f16(
                            &abstract_float,
                            wgsl_types::ShaderStage::Const,
                        )
                        .ok();
                    },
                    Literal::Bool(value) => Instance::Literal(LiteralInstance::Bool(*value)),
                }
            },
        };

        Some(instance)
    }

    fn eval_binary_op(
        &mut self,
        left: ExpressionId,
        right: ExpressionId,
        operation: BinaryOperation,
    ) -> Option<Instance> {
        use wgsl_types::syntax::BinaryOperator;

        let operator = match operation {
            BinaryOperation::Arithmetic(op) => match op {
                ArithmeticOperation::Addition => BinaryOperator::Addition,
                ArithmeticOperation::Subtraction => BinaryOperator::Subtraction,
                ArithmeticOperation::Multiplication => BinaryOperator::Multiplication,
                ArithmeticOperation::Division => BinaryOperator::Division,
                ArithmeticOperation::Remainder => BinaryOperator::Remainder,
                ArithmeticOperation::ShiftLeft => BinaryOperator::ShiftLeft,
                ArithmeticOperation::ShiftRight => BinaryOperator::ShiftRight,
                ArithmeticOperation::BitwiseOr => BinaryOperator::BitwiseOr,
                ArithmeticOperation::BitwiseAnd => BinaryOperator::BitwiseAnd,
                ArithmeticOperation::BitwiseXor => BinaryOperator::BitwiseXor,
            },
            BinaryOperation::Comparison(op) => match op {
                ComparisonOperation::Equality => BinaryOperator::Equality,
                ComparisonOperation::Inequality => BinaryOperator::Inequality,
                ComparisonOperation::LessThan => BinaryOperator::LessThan,
                ComparisonOperation::LessThanEqual => BinaryOperator::LessThanEqual,
                ComparisonOperation::GreaterThan => BinaryOperator::GreaterThan,
                ComparisonOperation::GreaterThanEqual => BinaryOperator::GreaterThanEqual,
            },
            BinaryOperation::Logical(op) => match op {
                LogicOperation::ShortCircuitAnd => BinaryOperator::ShortCircuitAnd,
                LogicOperation::ShortCircuitOr => BinaryOperator::ShortCircuitOr,
            },
        };

        let lhs = self.eval_expression(left)?.loaded().ok()?;
        let rhs = self.eval_expression(right)?.loaded().ok()?;
        wgsl_types::builtin::call_binary_op(operator, &lhs, &rhs, wgsl_types::ShaderStage::Const)
            .ok()
    }

    fn eval_unary_op(
        &mut self,
        expression: ExpressionId,
        operator: UnaryOperator,
    ) -> Option<Instance> {
        let operator: wgsl_types::syntax::UnaryOperator = match operator {
            UnaryOperator::Negation => wgsl_types::syntax::UnaryOperator::Negation,
            UnaryOperator::LogicalNegation => wgsl_types::syntax::UnaryOperator::LogicalNegation,
            UnaryOperator::AddressOf => wgsl_types::syntax::UnaryOperator::AddressOf,
            UnaryOperator::Indirection => wgsl_types::syntax::UnaryOperator::Indirection,
            UnaryOperator::BitwiseComplement => {
                wgsl_types::syntax::UnaryOperator::BitwiseComplement
            },
        };

        // Copied from wesl-rs
        let operand = self.eval_expression(expression)?;
        if operator == wgsl_types::syntax::UnaryOperator::AddressOf {
            operand.op_ref().ok()
        } else {
            let operand = operand.loaded().ok()?;
            wgsl_types::builtin::call_unary_op(operator, &operand).ok()
        }
    }

    pub fn evaluate_template_argument(
        &mut self,
        template_argument: ExpressionId,
    ) -> TemplateParameter {
        match &self.store[template_argument] {
            Expression::IdentExpression(ident_expression) => {
                let resolved_type = self.lower(
                    TypeContainer::Expression(template_argument),
                    &ident_expression.path,
                    &ident_expression.template_parameters,
                );
                match resolved_type {
                    Lowered::Type(r#type) => TemplateParameter::Type(r#type),
                    Lowered::TypeWithoutTemplate(_) => {
                        self.diagnostics.push(TypeLoweringError {
                            container: TypeContainer::Expression(template_argument),
                            kind: TypeLoweringErrorKind::MissingTemplate,
                        });
                        TemplateParameter::Type(TypeKind::Error.intern(self.database))
                    },
                    Lowered::Enumerant(enumerant) => TemplateParameter::Enumerant(enumerant),
                    Lowered::Function(_) | Lowered::BuiltinFunction => {
                        // function<another_function>()
                        self.diagnostics.push(TypeLoweringError {
                            container: TypeContainer::Expression(template_argument),
                            kind: TypeLoweringErrorKind::ExpectedFunctionToBeCalled(
                                ident_expression.path.clone(),
                            ),
                        });
                        TemplateParameter::Type(self.database.intern_type(TypeKind::Error))
                    },
                    Lowered::GlobalConstant(id) => {
                        TemplateParameter::Instance(self.database.eval(id).0.map(Instance::Literal))
                    },
                    Lowered::GlobalVariable(_)
                    | Lowered::Override(_)
                    | Lowered::Local(_) => {
                        TemplateParameter::Instance(self.eval_expression(template_argument))
                    },
                }
            },
            Expression::Missing
            | Expression::BinaryOperation { .. }
            | Expression::UnaryOperator { .. }
            | Expression::Field { .. }
            | Expression::Call { .. }
            | Expression::Index { .. }
            | Expression::Literal(_) => {
                TemplateParameter::Instance(self.eval_expression(template_argument))
            },
        }
    }

    pub fn eval_template_args(
        &mut self,
        container: TypeContainer,
        template_parameters: &[ExpressionId],
    ) -> TemplateParameters {
        let template_parameters: VecDeque<_> = template_parameters
            .iter()
            .map(|argument| (self.evaluate_template_argument(*argument), *argument))
            .collect();
        let length = template_parameters.len();
        TemplateParameters {
            container,
            inner: template_parameters,
            length,
        }
    }
}

/// A single template parameter.
#[derive(Clone, Debug, PartialEq)]
pub enum TemplateParameter {
    Type(Type),
    /// The error instance is encoded as a `None`.
    Instance(Option<Instance>),
    Enumerant(Enumerant),
}

pub struct TemplateParameters {
    container: TypeContainer,
    inner: VecDeque<(TemplateParameter, ExpressionId)>,
    length: usize,
}

impl TemplateParameters {
    pub fn has_next(&self) -> bool {
        !self.inner.is_empty()
    }

    pub fn next(&mut self) -> Option<(TemplateParameter, ExpressionId)> {
        self.inner.pop_front()
    }

    pub fn next_as_type(&mut self) -> Result<(Type, ExpressionId), TypeLoweringError> {
        match self.next() {
            Some((TemplateParameter::Type(r#type), id)) => Ok((r#type, id)),
            Some((_, id)) => Err(TypeLoweringError {
                container: TypeContainer::Expression(id),
                kind: TypeLoweringErrorKind::UnexpectedTemplateArgument("a type".to_owned()),
            }),
            None => Err(TypeLoweringError {
                container: self.container,
                kind: TypeLoweringErrorKind::MissingTemplateArgument("a type".to_owned()),
            }),
        }
    }

    pub fn next_as_instance(
        &mut self
    ) -> Result<(Option<Instance>, ExpressionId), TypeLoweringError> {
        match self.next() {
            Some((TemplateParameter::Instance(instance), id)) => Ok((instance, id)),
            Some((_, id)) => Err(TypeLoweringError {
                container: TypeContainer::Expression(id),
                kind: TypeLoweringErrorKind::UnexpectedTemplateArgument("an instance".to_owned()),
            }),
            None => Err(TypeLoweringError {
                container: self.container,
                kind: TypeLoweringErrorKind::MissingTemplateArgument("an instance".to_owned()),
            }),
        }
    }

    pub fn next_as_enumerant(&mut self) -> Result<(Enumerant, ExpressionId), TypeLoweringError> {
        match self.next() {
            Some((TemplateParameter::Enumerant(enumerant), id)) => Ok((enumerant, id)),
            Some((_, id)) => Err(TypeLoweringError {
                container: TypeContainer::Expression(id),
                kind: TypeLoweringErrorKind::UnexpectedTemplateArgument("an enum".to_owned()),
            }),
            None => Err(TypeLoweringError {
                container: self.container,
                kind: TypeLoweringErrorKind::MissingTemplateArgument("an enum".to_owned()),
            }),
        }
    }

    pub(crate) const fn len(&self) -> usize {
        self.length
    }

    pub const fn container(&self) -> &TypeContainer {
        &self.container
    }
}
