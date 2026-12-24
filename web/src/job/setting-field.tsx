import { RadioGroup, Slider, Switch } from "radix-ui";
import { useId, useState } from "react";
import type { NumberSetting, Setting, SettingValue } from "../api";
import { count } from "../format";

export function SettingField({
  setting,
  value,
  onChange,
}: {
  setting: Setting;
  value: SettingValue;
  onChange: (value: SettingValue) => void;
}) {
  const id = useId();
  if (setting.type === "number") {
    return (
      <NumberField
        setting={setting}
        value={Number(value)}
        onChange={onChange}
      />
    );
  }
  if (setting.type === "switch") {
    return (
      <div className="field field-row">
        <label htmlFor={id}>{setting.label}</label>
        <Switch.Root
          id={id}
          className="switch"
          checked={value === true}
          onCheckedChange={onChange}
        >
          <Switch.Thumb className="switch-thumb" />
        </Switch.Root>
      </div>
    );
  }
  return (
    <div className="field">
      <p id={id}>{setting.label}</p>
      <RadioGroup.Root
        className="choices"
        aria-labelledby={id}
        value={String(value)}
        onValueChange={onChange}
      >
        {setting.choices.map((choice) => (
          <RadioGroup.Item
            key={choice.value}
            value={choice.value}
            className="choice"
          >
            {choice.label}
          </RadioGroup.Item>
        ))}
      </RadioGroup.Root>
    </div>
  );
}

export function getNearestAllowed(
  { min, max, step }: NumberSetting,
  value: number,
) {
  const wholeSteps = Math.round((value - min) / step);
  const nearest = Number((min + wholeSteps * step).toFixed(6));
  return Math.min(max, Math.max(min, nearest));
}

function NumberField({
  setting,
  value,
  onChange,
}: {
  setting: NumberSetting;
  value: number;
  onChange: (value: number) => void;
}) {
  const { label, min, max, step } = setting;
  const id = useId();
  const [draft, setDraft] = useState<string>();

  const onType = (text: string) => {
    setDraft(text);
    const typed = Number(text.replaceAll(",", ""));
    if (!text.trim() || Number.isNaN(typed)) return;
    onChange(getNearestAllowed(setting, typed));
  };

  return (
    <div className="field">
      <div className="field-row">
        <label htmlFor={id}>{label}</label>
        <input
          id={id}
          className="number"
          inputMode="decimal"
          autoComplete="off"
          value={draft ?? count(value)}
          onChange={(event) => onType(event.target.value)}
          onBlur={() => setDraft(undefined)}
        />
      </div>
      <Slider.Root
        className="slider"
        min={min}
        max={max}
        step={step}
        value={[value]}
        onValueChange={([next = min]) => onChange(next)}
      >
        <Slider.Track className="slider-track">
          <Slider.Range className="slider-range" />
        </Slider.Track>
        <Slider.Thumb className="slider-thumb" aria-label={label} />
      </Slider.Root>
    </div>
  );
}
