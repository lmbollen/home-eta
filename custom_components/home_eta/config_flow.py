"""Set up: pick the home zone and the people to learn ETAs for."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback
from homeassistant.helpers.selector import EntitySelector, EntitySelectorConfig

from .const import CONF_PERSONS, CONF_ZONE, DOMAIN

PERSONS_SELECTOR = EntitySelector(EntitySelectorConfig(domain="person", multiple=True))


class HomeEtaConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 1

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            if not user_input.get(CONF_PERSONS):
                errors[CONF_PERSONS] = "no_persons"
            else:
                await self.async_set_unique_id(user_input[CONF_ZONE])
                self._abort_if_unique_id_configured()
                zone = self.hass.states.get(user_input[CONF_ZONE])
                title = zone.name if zone else user_input[CONF_ZONE]
                return self.async_create_entry(title=f"ETA to {title}", data=user_input)
        schema = vol.Schema(
            {
                vol.Required(CONF_ZONE, default="zone.home"): EntitySelector(
                    EntitySelectorConfig(domain="zone")
                ),
                vol.Required(CONF_PERSONS): PERSONS_SELECTOR,
            }
        )
        return self.async_show_form(step_id="user", data_schema=schema, errors=errors)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return HomeEtaOptionsFlow()


class HomeEtaOptionsFlow(OptionsFlow):
    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            if user_input.get(CONF_PERSONS):
                return self.async_create_entry(data=user_input)
            errors[CONF_PERSONS] = "no_persons"
        current = self.config_entry.options.get(CONF_PERSONS, self.config_entry.data[CONF_PERSONS])
        schema = vol.Schema({vol.Required(CONF_PERSONS, default=current): PERSONS_SELECTOR})
        return self.async_show_form(step_id="init", data_schema=schema, errors=errors)
