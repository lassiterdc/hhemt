from pathlib import Path
from typing import Any, get_args

import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticUndefined
from tabulate import tabulate

from hhemt.plot_utils import print_json_file_tree

# --- Declarative field metadata: ONE declaration, TWO consumers --------------
#
# A field's conditional applicability, its conditional requiredness, and its
# closed-set option glossary are declared HERE -- on the field, inside
# `Field(json_schema_extra=...)`. Two consumers read the SAME declaration:
#
#   (1) `cfgBaseModel._enforce_required_when` below  -- validation
#   (2) `hhemt.report_renderers.metadata`            -- the Reproduction Guide
#
# There is no second, hand-written enforcement site, so the rendered "Required"
# cell CANNOT disagree with what is enforced -- which is the defect this
# replaces: `hpc_total_job_duration_min`'s description named
# `1_job_many_srun_tasks` while its validator required it under `batch_job`.
#
# Precedent: `json_schema_extra={"toolkit_owned_output": True}` is already read
# by two consumers (validation.py and `_check_paths_exist` below). A THIRD key,
# `toolkit_clones_into`, rides the same channel and is read by exactly one
# consumer, `report_renderers/metadata._toolkit_clones_into` -- deliberately a
# separate key, because the existence-skip sentinel and the Reproduction
# Guide's "the toolkit builds into it" cell are unrelated claims and one flag
# carrying both rendered `analysis_dir` as Required when it is optional. This
# extends that idiom rather than opening a second metadata channel.
#
# VERSION CONSTRAINT: stacked `json_schema_extra` payloads merge additively from
# pydantic 2.9 and not before, so a field must carry exactly ONE
# `json_schema_extra=`; build the whole payload with `field_meta()`. That keeps the
# metadata independent of how any supported pydantic release merges stacked payloads.


def when(field: str, *values: Any) -> dict[str, Any]:
    """One trigger clause: `field` holds one of `values`.

    A LIST, not a scalar equality, because five of the conditional fields in
    this codebase are required when a toggle is FALSE -- `when("toggle_x", False)`
    must be expressible in the same grammar as `when("mode", "batch_job")`.
    """
    return {"field": field, "in": list(values)}


def field_meta(
    *,
    applies_when: list[dict[str, Any]] | None = None,
    required_when: list[dict[str, Any]] | None = None,
    options: dict[str, str] | None = None,
    **passthrough: Any,
) -> dict[str, Any]:
    """Build a field's whole `json_schema_extra` payload.

    `applies_when` and `required_when` are DELIBERATELY separate keys, not one
    conflated flag: `hpc_total_job_duration_min` is applicable under BOTH HPC
    execution methods and required under only one of them, and a single key
    cannot say that without lying about one of the two.

    `passthrough` carries any other key (such as `toolkit_owned_output` or
    `toolkit_clones_into`) so a field that needs one alongside a declaration builds
    one payload rather than stacking two. Not established by any current caller: no
    `field_meta()` call passes a passthrough key today. The two software-directory
    fields, which carry both of those keys together, write them as a plain
    `json_schema_extra` dict because they declare no `applies_when`, `required_when`
    or `options`.
    """
    extra: dict[str, Any] = dict(passthrough)
    if applies_when:
        extra["applies_when"] = applies_when
    if required_when:
        extra["required_when"] = required_when
    if options:
        extra["options"] = options
    return extra


def declared(field_info: Any, key: str) -> Any:
    """Read one declaration key off a FieldInfo. `None` when undeclared.

    The presence test is what makes the whole mechanism degrade gracefully: a
    field with no declaration yields `None` at every call site, so both
    consumers take their pre-existing branch unchanged.
    """
    extra = getattr(field_info, "json_schema_extra", None)
    return extra.get(key) if isinstance(extra, dict) else None


def render_clauses(clauses: list[dict[str, Any]]) -> str:
    """Human-readable rendering of trigger clauses, for the report table.

    `multi_sim_run_method is batch_job` / `run_mode is one of gpu, hybrid`.
    """
    parts: list[str] = []
    for clause in clauses:
        values = clause["in"]
        joined = str(values[0]) if len(values) == 1 else "one of " + ", ".join(str(v) for v in values)
        parts.append(f"{clause['field']} is {joined}")
    return "; ".join(parts)


def _unwrap_single_optional(annotation: Any) -> Any:
    """Return `X` for an annotation `X | None`; return any other annotation unchanged.

    Only a union of exactly ONE non-None member and None is unwrapped. A union with
    two or more non-None members (a Literal ORed with a list of a Literal) is
    returned as-is, so the glossary check that calls this still refuses it rather
    than comparing a glossary against only one of its members.
    """
    members = get_args(annotation)
    non_none = [m for m in members if m is not type(None)]
    if type(None) in members and len(non_none) == 1:
        return non_none[0]
    return annotation


class cfgBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @staticmethod
    def _get_field_descriptions(model_cls):
        data = {field_name: field_info.description or "" for field_name, field_info in model_cls.model_fields.items()}
        sr = pd.Series(data)
        sr.index.name = "attr_name"
        sr.name = "desc"
        return sr

    @staticmethod
    def _get_field_optionality(model_cls):
        """
        Intended to return a Series with field names as index and True/False for
        optionality. It does NOT discriminate: under pydantic v2 a required field's
        default is `PydanticUndefined`, not `...`, so `field.default is not ...` is True
        for every field and the `or` short-circuits before `field.allow_none` (a
        pydantic-v1 attribute that v2's FieldInfo does not have) is ever read. Measured
        on `analysis_config`: 77 of 77 fields report True while 17 are required
        (`is_required()`).
        Nothing in src/ or tests/ calls this method.
        """
        data = {}
        for name, field in model_cls.model_fields.items():
            is_optional = field.default is not ... or field.allow_none
            data[name] = is_optional
        sr = pd.Series(data)
        sr.index.name = "attr_name"
        sr.name = "optional"
        return sr

    def cfg_dic_to_df(self):
        s_vals = pd.DataFrame(self, columns=["attr_name", "val"]).set_index("attr_name")["val"]
        s_descs = self._get_field_descriptions(self.__class__)
        df_vars = pd.concat([s_descs, s_vals], axis=1)
        return df_vars

    def print_files_defined_in_yaml(self):
        print_json_file_tree(self.model_dump())

    def display_tabulate_cfg(self, col1_width=25, col2_width=50, col3_width=50):
        data = self.cfg_dic_to_df()

        lst_rows = []
        for idx, row in data.iterrows():
            vals_as_list = [
                str(idx),
                str(row.desc),
                (  # even coerced as strings, True and False cause line splitting to fail so they need to be modified
                    str(row.val).lower() if str(row.val) in ["True", "False"] else str(row.val)
                ),
            ]
            lst_rows.append(vals_as_list)

        print(
            tabulate(
                lst_rows,
                headers=[str(data.index.name)] + list(data.columns),
                tablefmt="grid",
                maxcolwidths=[25, 60, 60],
            )
        )

    # VALIDATION
    @staticmethod
    def validate_from_toggle(
        values: dict[str, Any],
        toggle_varname: str,
        lst_rqrd_if_true: list[str],
        lst_rqrd_if_false: list[str],
    ) -> tuple[list[str], list[str]]:
        """
        Validate that required fields are provided depending on a toggle.

        Additionally, for fields that are Path-like, validate that the file exists.

        Returns:
            failing_vars: list of field names that failed
            errors: list of error messages
        """
        failing_vars: list[str] = []
        errors: list[str] = []
        toggle = values.get(toggle_varname)
        required_fields = lst_rqrd_if_true if toggle else lst_rqrd_if_false
        for var in required_fields:
            val = values.get(var)
            # Check for presence
            if val is None:
                errors.append(f"{var} must be provided if {toggle_varname} is {'True' if toggle else 'False'}")
                failing_vars.append(var)
                continue
            # Check if Path exists
            if isinstance(val, Path):
                p = val.expanduser()
                if not p.exists():
                    errors.append(f"{var} path does not exist: {p}")
                    failing_vars.append(var)
        return failing_vars, errors

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Fail at IMPORT time when an `options` glossary drifts from its Literal.

        This is the structural anti-drift guarantee for closed-set fields. A test
        can be skipped or forgotten; an import cannot. Adding a member to a
        `Literal` without adding it to the glossary raises here, at class-definition
        time, before any test runs.

        Union annotations -- a Literal ORed with a list of a Literal, as on
        `clear_raw` and `remove_after_processing` -- are REFUSED rather than
        silently accepted: `get_args` on a union returns the union members, not
        the string values, so the parity check could not actually check anything.
        Fail closed and name the field.

        The one union that IS checked is "a Literal, or None" (an optional
        closed-set field such as `dataset_license`): `_unwrap_single_optional`
        strips the None before the parity check, so the glossary is compared
        with the Literal's own strings. Without that step such a field could
        carry no glossary at all, because its `get_args` would be the Literal
        type and NoneType rather than strings.
        """
        super().__pydantic_init_subclass__(**kwargs)
        for name, field_info in cls.model_fields.items():
            options = declared(field_info, "options")
            if options is None:
                continue
            legal = set(get_args(_unwrap_single_optional(field_info.annotation)))
            if not legal or not all(isinstance(v, str) for v in legal):
                raise TypeError(
                    f"{cls.__name__}.{name}: options= is declared on a field whose "
                    f"annotation is not a flat Literal of strings "
                    f"({field_info.annotation!r}); the option/annotation parity check "
                    f"cannot be performed, so the declaration is refused."
                )
            if set(options) != legal:
                raise TypeError(
                    f"{cls.__name__}.{name}: options keys {sorted(options)} != "
                    f"Literal members {sorted(legal)}. The glossary has drifted from "
                    f"the type; update whichever is stale."
                )

    @model_validator(mode="before")
    @classmethod
    def _enforce_required_when(cls, values: Any) -> Any:
        """Enforce every `required_when` declaration on this model. THE ONLY SITE.

        Generic over all fields, so a new conditional requirement is landed by
        annotating the field and nothing else. There is deliberately no
        per-field hand-written counterpart to fall out of step with the
        rendered table.

        `mode="before"` sees RAW input, so a trigger field absent from `values`
        must fall back to its DECLARED DEFAULT. A naive `values.get(trigger_name)`
        returns None and silently exempts every YAML that omits the trigger --
        and `multi_sim_run_method` defaults to "local", so omission is the
        common case and the bug would be invisible.
        """
        if not isinstance(values, dict):
            return values
        errors: list[str] = []
        for name, field_info in cls.model_fields.items():
            clauses = declared(field_info, "required_when")
            if not clauses:
                continue
            for clause in clauses:
                trigger_name = clause["field"]
                if trigger_name in values:
                    trigger = values[trigger_name]
                else:
                    trigger_field = cls.model_fields.get(trigger_name)
                    if trigger_field is None:
                        raise TypeError(f"{cls.__name__}.{name}: required_when names an unknown field {trigger_name!r}")
                    default = trigger_field.default
                    trigger = None if default is PydanticUndefined else default
                if trigger in clause["in"] and values.get(name) is None:
                    errors.append(f"{name} is required when {render_clauses([clause])}")
        if errors:
            raise ValueError("; ".join(errors))
        return values

    # mode="after" is LOAD-BEARING. Under mode="before" the value arrives in whatever
    # shape the caller supplied, so the isinstance(v, Path) below was not a type guard
    # on a "*" validator -- it was the de facto FIELD SELECTOR, selecting only fields
    # that already held a Path object. A config parsed from YAML carries str, so the
    # existence check never fired on the load path and this validator's docstring
    # promise held only for the model_dump(mode="python") re-validation path. Widening
    # the isinstance to (str, Path) is NOT the fix: in before mode that reaches every
    # string field in every config (colormaps, markers, partition names) and makes the
    # package unimportable at report.py's DEFAULT_REPORT_CONFIG. In after mode pydantic
    # has already coerced, so a Path-annotated field arrives as a Path whatever the
    # entry shape was and isinstance(v, Path) becomes a CORRECT selector: Path | None is
    # handled by the None short-circuit, and list[Path] correctly declines because
    # config/analysis.py::_check_static_plot_configs_exist already owns the element-wise case.
    @field_validator("*", mode="after")
    @classmethod
    def _check_paths_exist(cls, v: Any, info) -> Any:
        """
        Validate that all Path-like fields exist.
        Skips non-path fields automatically, and skips fields marked
        json_schema_extra={"toolkit_owned_output": True} — those name
        directories the clone/build gate CREATES at run/setup time, so
        they legitimately do not exist at config-load time.
        """
        if v is None:
            return v  # allow optional
        # Skip toolkit-owned OUTPUT path fields (created by the clone/build
        # gate at run/setup, not user-provided inputs). Must precede the
        # isinstance(v, Path) check. Under mode="after" pydantic has coerced
        # EVERY Path-annotated field, so the existence branch would otherwise
        # fire on all of them, not only on the model_dump(mode="python")
        # re-validation path this comment originally described. The skip is
        # therefore load-bearing on every entry shape. Do not move it below
        # the isinstance check. See system.py TRITONSWMM/SWMM clone gates.
        field_info = cls.model_fields.get(info.field_name)
        extra = field_info.json_schema_extra if field_info is not None else None
        if isinstance(extra, dict) and extra.get("toolkit_owned_output"):
            return v
        # In mode="after" a Path-annotated field ALWAYS arrives as a Path, whatever the
        # entry shape was, so this isinstance is the FIELD SELECTOR, not a fallback.
        # A list[Path] arrives as a list and correctly declines here.
        if isinstance(v, Path):
            p = Path(v).expanduser()
            # DOCUMENT-LEVEL LOAD MODE, read from pydantic's validation context because the
            # claim is about the DOCUMENT being validated, not about any field.
            #   runnable (default) -- every declared input resolves now.
            #   template           -- the path strings are not yet paths (an unexpanded
            #                         ${DATA_DIR} placeholder); existence is ill-formed.
            #   metadata           -- the paths are final, but THIS read does not require
            #                         them and asserts nothing about them.
            # The skip is deliberately here, INSIDE the selector and AFTER expanduser, so
            # the ONLY thing a non-runnable intent changes is the existence assertion --
            # the stored value is normalized identically on every path.
            # ABSENT CONTEXT IS STRICT: a caller that says nothing gets the check, and a
            # direct constructor cannot carry context and so cannot opt out.
            context = getattr(info, "context", None) or {}
            if context.get("existence", "runnable") != "runnable":
                return p
            if not p.exists():
                raise ValueError(f"File does not exist: {p}")
            return p  # pydantic already coerced; this returns the expanduser-normalized value
        # every non-Path-annotated field is ignored
        return v
