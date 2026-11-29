use knuffel::errors::DecodeError;
use niri_ipc::{ColumnDisplay, SizeChange};

use crate::appearance::{
    Border, FocusRing, InsertHint, Shadow, TabIndicator, DEFAULT_BACKGROUND_COLOR,
};
use crate::utils::{expect_only_children, Flag, MergeWith};
use crate::{BorderRule, Color, FloatOrInt, InsertHintPart, ShadowRule, TabIndicatorPart};

#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub focus_ring: FocusRing,
    pub border: Border,
    pub shadow: Shadow,
    pub tab_indicator: TabIndicator,
    pub insert_hint: InsertHint,
    pub preset_column_widths: Vec<PresetSize>,
    pub default_column_width: Option<PresetSize>,
    pub preset_window_heights: Vec<PresetSize>,
    pub center_focused_column: CenterFocusedColumn,
    pub always_center_single_column: bool,
    pub center_first_column: CenterFirstColumn,
    pub empty_workspace_above_first: bool,
    pub view_lock: bool,
    pub default_column_display: ColumnDisplay,
    pub gaps: Gaps,
    pub struts: Struts,
    pub background_color: Color,
    pub fullscreen_backdrop_color: Color,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            focus_ring: FocusRing::default(),
            border: Border::default(),
            shadow: Shadow::default(),
            tab_indicator: TabIndicator::default(),
            insert_hint: InsertHint::default(),
            preset_column_widths: vec![
                PresetSize::Proportion(1. / 3.),
                PresetSize::Proportion(0.5),
                PresetSize::Proportion(2. / 3.),
            ],
            default_column_width: Some(PresetSize::Proportion(0.5)),
            center_focused_column: CenterFocusedColumn::Never,
            always_center_single_column: false,
            center_first_column: CenterFirstColumn::default(),
            empty_workspace_above_first: false,
            view_lock: false,
            default_column_display: ColumnDisplay::Normal,
            gaps: Gaps::default(),
            struts: Struts::default(),
            preset_window_heights: vec![
                PresetSize::Proportion(1. / 3.),
                PresetSize::Proportion(0.5),
                PresetSize::Proportion(2. / 3.),
            ],
            background_color: DEFAULT_BACKGROUND_COLOR,
            fullscreen_backdrop_color: Color::from_array_unpremul([0., 0., 0., 1.]),
        }
    }
}

impl MergeWith<LayoutPart> for Layout {
    fn merge_with(&mut self, part: &LayoutPart) {
        merge!(
            (self, part),
            focus_ring,
            border,
            shadow,
            tab_indicator,
            insert_hint,
            always_center_single_column,
            center_first_column,
            empty_workspace_above_first,
            view_lock,
            gaps,
        );

        merge_clone!(
            (self, part),
            preset_column_widths,
            preset_window_heights,
            center_focused_column,
            default_column_display,
            struts,
            background_color,
            fullscreen_backdrop_color,
        );

        if let Some(x) = part.default_column_width {
            self.default_column_width = x.0;
        }

        if self.preset_column_widths.is_empty() {
            self.preset_column_widths = Layout::default().preset_column_widths;
        }

        if self.preset_window_heights.is_empty() {
            self.preset_window_heights = Layout::default().preset_window_heights;
        }
    }
}

#[derive(knuffel::Decode, Debug, Default, Clone, PartialEq)]
pub struct LayoutPart {
    #[knuffel(child)]
    pub focus_ring: Option<BorderRule>,
    #[knuffel(child)]
    pub border: Option<BorderRule>,
    #[knuffel(child)]
    pub shadow: Option<ShadowRule>,
    #[knuffel(child)]
    pub tab_indicator: Option<TabIndicatorPart>,
    #[knuffel(child)]
    pub insert_hint: Option<InsertHintPart>,
    #[knuffel(child, unwrap(children))]
    pub preset_column_widths: Option<Vec<PresetSize>>,
    #[knuffel(child)]
    pub default_column_width: Option<DefaultPresetSize>,
    #[knuffel(child, unwrap(children))]
    pub preset_window_heights: Option<Vec<PresetSize>>,
    #[knuffel(child, unwrap(argument))]
    pub center_focused_column: Option<CenterFocusedColumn>,
    #[knuffel(child)]
    pub always_center_single_column: Option<Flag>,
    #[knuffel(child)]
    pub center_first_column: Option<CenterFirstColumn>,
    #[knuffel(child)]
    pub empty_workspace_above_first: Option<Flag>,
    #[knuffel(child)]
    pub view_lock: Option<Flag>,
    #[knuffel(child, unwrap(argument, str))]
    pub default_column_display: Option<ColumnDisplay>,
    #[knuffel(child)]
    pub gaps: Option<Gaps>,
    #[knuffel(child)]
    pub struts: Option<Struts>,
    #[knuffel(child)]
    pub background_color: Option<Color>,
    #[knuffel(child)]
    pub fullscreen_backdrop_color: Option<Color>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CenterFirstColumn {
    pub enabled: bool,
    pub jitter: f64,
}

impl MergeWith<CenterFirstColumn> for CenterFirstColumn {
    fn merge_with(&mut self, part: &Self) {
        *self = *part;
    }
}

impl<S: knuffel::traits::ErrorSpan> knuffel::Decode<S> for CenterFirstColumn {
    fn decode_node(
        node: &knuffel::ast::SpannedNode<S>,
        ctx: &mut knuffel::decode::Context<S>,
    ) -> Result<Self, DecodeError<S>> {
        if let Some(type_name) = &node.type_name {
            ctx.emit_error(DecodeError::unexpected(
                type_name,
                "type name",
                "no type name expected for this node",
            ));
        }
        for name in node.properties.keys() {
            ctx.emit_error(DecodeError::unexpected(
                name,
                "property",
                format!("unexpected property `{}`", name.escape_default()),
            ));
        }
        for child in node.children() {
            ctx.emit_error(DecodeError::unexpected(
                child,
                "node",
                format!("unexpected node `{}`", child.node_name.escape_default()),
            ));
        }

        let mut iter_args = node.arguments.iter();
        let jitter = if let Some(first) = iter_args.next() {
            let val: FloatOrInt<0, 1> = knuffel::traits::DecodeScalar::decode(first, ctx)?;
            if !(0.0..=0.5).contains(&val.0) {
                ctx.emit_error(DecodeError::conversion(
                    &first.literal,
                    "center-first-column jitter must be between 0.0 and 0.5",
                ));
                0.0
            } else {
                val.0
            }
        } else {
            0.0
        };

        for extra in iter_args {
            ctx.emit_error(DecodeError::unexpected(
                &extra.literal,
                "argument",
                "unexpected argument",
            ));
        }

        Ok(Self {
            enabled: true,
            jitter,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gaps {
    pub min: f64,
    pub max: f64,
}

impl Default for Gaps {
    fn default() -> Self {
        Self { min: 16., max: 16. }
    }
}

impl From<f64> for Gaps {
    fn from(value: f64) -> Self {
        Self {
            min: value,
            max: value,
        }
    }
}

impl MergeWith<Gaps> for Gaps {
    fn merge_with(&mut self, part: &Gaps) {
        *self = *part;
    }
}

impl Gaps {
    pub fn nominal(self) -> f64 {
        (self.min + self.max) / 2.
    }

    pub fn is_random(self) -> bool {
        self.min < self.max
    }

    pub fn sample(self) -> f64 {
        if self.min >= self.max {
            self.min
        } else {
            (self.min + fastrand::f64() * (self.max - self.min))
                .round()
                .clamp(self.min, self.max)
        }
    }
}

impl<S: knuffel::traits::ErrorSpan> knuffel::Decode<S> for Gaps {
    fn decode_node(
        node: &knuffel::ast::SpannedNode<S>,
        ctx: &mut knuffel::decode::Context<S>,
    ) -> Result<Self, DecodeError<S>> {
        if let Some(type_name) = &node.type_name {
            ctx.emit_error(DecodeError::unexpected(
                type_name,
                "type name",
                "no type name expected for this node",
            ));
        }
        for name in node.properties.keys() {
            ctx.emit_error(DecodeError::unexpected(
                name,
                "property",
                format!("unexpected property `{}`", name.escape_default()),
            ));
        }
        for child in node.children() {
            ctx.emit_error(DecodeError::unexpected(
                child,
                "node",
                format!("unexpected node `{}`", child.node_name.escape_default()),
            ));
        }

        let mut iter_args = node.arguments.iter();
        let first = iter_args
            .next()
            .ok_or_else(|| DecodeError::missing(node, "additional argument `gaps` is required"))?;
        let min: FloatOrInt<0, 65535> = knuffel::traits::DecodeScalar::decode(first, ctx)?;

        let max = if let Some(second) = iter_args.next() {
            let max: FloatOrInt<0, 65535> = knuffel::traits::DecodeScalar::decode(second, ctx)?;
            if min.0 > max.0 {
                ctx.emit_error(DecodeError::conversion(
                    &second.literal,
                    "max gap must be greater than or equal to min gap",
                ));
                min
            } else {
                max
            }
        } else {
            min
        };

        for extra in iter_args {
            ctx.emit_error(DecodeError::unexpected(
                &extra.literal,
                "argument",
                "unexpected argument",
            ));
        }

        Ok(Self {
            min: min.0,
            max: max.0,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PresetSize {
    Proportion(f64),
    ProportionRange(f64, f64),
    Fixed(i32),
    FixedRange(i32, i32),
}

impl PresetSize {
    pub fn resolve_random(self) -> Self {
        match self {
            Self::ProportionRange(min, max) => {
                if min >= max {
                    Self::Proportion(min)
                } else {
                    Self::Proportion(min + fastrand::f64() * (max - min))
                }
            }
            Self::FixedRange(min, max) => {
                if min >= max {
                    Self::Fixed(min)
                } else {
                    Self::Fixed(fastrand::i32(min..=max))
                }
            }
            exact => exact,
        }
    }

    pub fn midpoint(self) -> Self {
        match self {
            Self::ProportionRange(min, max) => Self::Proportion((min + max) / 2.),
            Self::FixedRange(min, max) => Self::Fixed(min + (max - min) / 2),
            exact => exact,
        }
    }
}

impl<S: knuffel::traits::ErrorSpan> knuffel::Decode<S> for PresetSize {
    fn decode_node(
        node: &knuffel::ast::SpannedNode<S>,
        ctx: &mut knuffel::decode::Context<S>,
    ) -> Result<Self, DecodeError<S>> {
        if let Some(type_name) = &node.type_name {
            ctx.emit_error(DecodeError::unexpected(
                type_name,
                "type name",
                "no type name expected for this node",
            ));
        }
        for name in node.properties.keys() {
            ctx.emit_error(DecodeError::unexpected(
                name,
                "property",
                format!("unexpected property `{}`", name.escape_default()),
            ));
        }
        for child in node.children() {
            ctx.emit_error(DecodeError::unexpected(
                child,
                "node",
                format!("unexpected node `{}`", child.node_name.escape_default()),
            ));
        }

        let mut iter_args = node.arguments.iter();
        match &**node.node_name {
            "proportion" => {
                let first = iter_args.next().ok_or_else(|| {
                    DecodeError::missing(node, "additional argument `proportion` is required")
                })?;
                let min: crate::utils::FloatOrInt<0, 10000> =
                    knuffel::traits::DecodeScalar::decode(first, ctx)?;
                let min = min.0;
                let rv = if let Some(second) = iter_args.next() {
                    let max: crate::utils::FloatOrInt<0, 10000> =
                        knuffel::traits::DecodeScalar::decode(second, ctx)?;
                    let max = max.0;
                    if min > max {
                        ctx.emit_error(DecodeError::conversion(
                            &second.literal,
                            "max proportion must be greater than or equal to min proportion",
                        ));
                        Self::Proportion(min)
                    } else {
                        Self::ProportionRange(min, max)
                    }
                } else {
                    Self::Proportion(min)
                };
                for extra in iter_args {
                    ctx.emit_error(DecodeError::unexpected(
                        &extra.literal,
                        "argument",
                        "unexpected argument",
                    ));
                }
                Ok(rv)
            }
            "fixed" => {
                let first = iter_args.next().ok_or_else(|| {
                    DecodeError::missing(node, "additional argument `fixed` is required")
                })?;
                let min: i32 = knuffel::traits::DecodeScalar::decode(first, ctx)?;
                let rv = if let Some(second) = iter_args.next() {
                    let max: i32 = knuffel::traits::DecodeScalar::decode(second, ctx)?;
                    if min > max {
                        ctx.emit_error(DecodeError::conversion(
                            &second.literal,
                            "max fixed size must be greater than or equal to min fixed size",
                        ));
                        Self::Fixed(min)
                    } else {
                        Self::FixedRange(min, max)
                    }
                } else {
                    Self::Fixed(min)
                };
                for extra in iter_args {
                    ctx.emit_error(DecodeError::unexpected(
                        &extra.literal,
                        "argument",
                        "unexpected argument",
                    ));
                }
                Ok(rv)
            }
            other => Err(DecodeError::unexpected(
                &node.node_name,
                "node",
                format!("unexpected node `{}`", other.escape_default()),
            )),
        }
    }
}

impl From<PresetSize> for SizeChange {
    fn from(value: PresetSize) -> Self {
        match value.resolve_random() {
            PresetSize::Proportion(prop) => SizeChange::SetProportion(prop * 100.),
            PresetSize::Fixed(fixed) => SizeChange::SetFixed(fixed),
            PresetSize::ProportionRange(..) | PresetSize::FixedRange(..) => unreachable!(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultPresetSize(pub Option<PresetSize>);

#[derive(knuffel::Decode, Debug, Default, Clone, Copy, PartialEq)]
pub struct Struts {
    #[knuffel(child, unwrap(argument), default)]
    pub left: FloatOrInt<-65535, 65535>,
    #[knuffel(child, unwrap(argument), default)]
    pub right: FloatOrInt<-65535, 65535>,
    #[knuffel(child, unwrap(argument), default)]
    pub top: FloatOrInt<-65535, 65535>,
    #[knuffel(child, unwrap(argument), default)]
    pub bottom: FloatOrInt<-65535, 65535>,
}

#[derive(knuffel::DecodeScalar, Debug, Default, PartialEq, Eq, Clone, Copy)]
pub enum CenterFocusedColumn {
    /// Focusing a column will not center the column.
    #[default]
    Never,
    /// The focused column will always be centered.
    Always,
    /// Focusing a column will center it if it doesn't fit on the screen together with the
    /// previously focused column.
    OnOverflow,
}

impl<S> knuffel::Decode<S> for DefaultPresetSize
where
    S: knuffel::traits::ErrorSpan,
{
    fn decode_node(
        node: &knuffel::ast::SpannedNode<S>,
        ctx: &mut knuffel::decode::Context<S>,
    ) -> Result<Self, DecodeError<S>> {
        expect_only_children(node, ctx);

        let mut children = node.children();

        if let Some(child) = children.next() {
            if let Some(unwanted_child) = children.next() {
                ctx.emit_error(DecodeError::unexpected(
                    unwanted_child,
                    "node",
                    "expected no more than one child",
                ));
            }
            PresetSize::decode_node(child, ctx).map(Some).map(Self)
        } else {
            Ok(Self(None))
        }
    }
}
